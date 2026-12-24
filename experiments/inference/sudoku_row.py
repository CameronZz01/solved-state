"""Single-clue, three-start reference run and outcome replay. See README.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FAMILY = {'trm': 1, 'gram': 2, 'eqr': 3}
DISPLAY = {'trm': 'ICS-TRM', 'gram': 'GRAM', 'eqr': 'ICS-EqR'}
DATES = {'b1': 20261208, 'b2': 20261214}
BRANCH = {'R': 'warm', 'U': 'swap_L1', 'F': 'cold'}
STEPS = 16
BATCH = 64
PINS = json.loads((HERE / 'pins.json').read_text())
spec = importlib.util.spec_from_file_location('task_sudoku', ROOT.parent / 'tasks/sudoku.py')
task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(task)


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def key(b, family, seed):
    return f'{b}_{family}_{seed}'


def pairs(b):
    records = [r for r in task.read_manifest() if r['cohort'] == b]
    p = np.array([int(r['swap_index']) for r in records])
    step = np.array([int(r['depth']) for r in records])
    check(np.array_equal(p, task.swap_indices(step)), 'Bad reciprocal matches')
    return np.where(p < 0, np.arange(len(p)), p)


def inputs(b, source):
    records = [r for r in task.read_manifest() if r['cohort'] == b]
    x = task.read_inputs(source, [int(r['source_row']) for r in records])
    data = task.build(records, x)
    x = data['inputs'][:, :2, :]
    y = np.array([[task.solve_unique(g) for g in row] for row in x], dtype=np.uint8)
    check(np.all(np.any(y[:, 0] != y[:, 1], -1)), 'An edited label did not change')
    return x, y, data['rows']


def verify_sources(fam, seed, ics, checkpoint):
    for relative, digest in PINS['source'].items():
        check(sha(ics / relative) == digest, 'Source mismatch: ' + relative)
    for filename, digest in PINS['models'][f'{fam}_{seed}'].items():
        check(sha(checkpoint / filename) == digest, 'Model mismatch: ' + filename)


def inference(b, fam, seed, ics, checkpoint, device, x, partner):
    """One forward pass of all starts per source batch and stream. No optimizer."""
    verify_sources(fam, seed, ics, checkpoint)
    import torch
    if device == 'mps':
        check(fam == 'trm' and torch.backends.mps.is_available(),
              'MPS is a sensitivity path for deterministic TRM only')
    if device == 'cuda':
        check(torch.cuda.is_available(), 'CUDA unavailable. Select CPU explicitly to change device.')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    sys.path.insert(0, str(ics.resolve()))
    if fam == 'trm':
        from ics.trm.model import load_trm as load
    elif fam == 'gram':
        from ics_baselines.gram.model import load_gram as load
    else:
        from ics_baselines.eqr.model import load_eqr as load
    check(Path(sys.modules[load.__module__].__file__).resolve().is_relative_to(ics.resolve()),
          'Unexpected ICS import')
    dtype = 'float32' if fam == 'trm' else 'bfloat16'
    net = load(checkpoint, device=device, dtype=dtype)
    check(net.inner.forward_dtype == getattr(torch, dtype) and not net.training, 'Unexpected model mode')
    dev = torch.device(device)
    streams = 1 if fam == 'trm' else 2
    grid = {}
    for name in ('old', *BRANCH.values()):
        dims = (streams, len(x), STEPS)
        grid[name] = np.empty((*dims, 81), np.uint8)
        grid[name+'_q'] = np.empty(dims, np.float32)

    def generator(stream, batch, stage):
        if fam == 'trm':
            return None
        seed_seq = np.random.SeedSequence([DATES[b], FAMILY[fam], seed, stream, batch, stage])
        value = int(seed_seq.generate_state(1, np.uint64)[0]) & (2**63 - 1)
        return torch.Generator(device=dev).manual_seed(value)

    def start(n, rng):
        return net.initial_state(n, rng) if fam == 'eqr' else net.initial_state(n)

    def rollout(arm, stream, slc, board, initial, rng):
        high, low = (z.clone() for z in initial)
        for t in range(STEPS):
            if fam == 'trm':
                ids = torch.zeros(len(board), device=dev, dtype=torch.int32)
                high, low, logits, q = net.segment(high, low, board, ids)
            else:
                high, low, logits, q = net.step(high, low, board, rng)[:4]
            grid[arm][stream, slc, t] = logits.float().argmax(-1).to(torch.uint8).cpu().numpy()
            grid[arm+'_q'][stream, slc, t] = q.float().cpu().numpy()
        return high, low

    with torch.inference_mode():
        for batch, offset in enumerate(range(0, len(x), BATCH)):
            slc = slice(offset, offset+BATCH)
            a, target = [torch.from_numpy(np.ascontiguousarray(x[slc,k], dtype=np.int32)).to(dev)
                         for k in (0, 1)]
            p = partner[slc] - offset
            check(np.all((p>=0) & (p<len(a))), 'Partner outside source batch')
            idx = torch.from_numpy(p.astype(np.int64)).to(dev)
            for s in range(streams):
                rng = generator(s, batch, 1)
                original = rollout('old', s, slc, a, start(len(a), rng), rng)
                fresh = start(len(a), generator(s, batch, 2))
                swapped = tuple(z.index_select(0, idx) for z in original)
                for arm, state in [('warm', original), ('cold', fresh), ('swap_L1', swapped)]:
                    rollout(arm, s, slc, target, state, generator(s, batch, 3))
    return grid


def to_events(grid, y):
    """Reference booleans for all 16 updates, including the solved-state gate."""
    ans = {}
    for name in ('old', *BRANCH.values()):
        dec = grid[name][:,:,:STEPS]
        q = grid[name+'_q'][:,:,:STEPS]
        check(dec.shape == (*q.shape, 81) and np.isfinite(q).all(), 'Output dimensionality or q')
        target = y[:, int(name!='old')]
        ans[name] = (dec==target[None,:,None,:]).all(-1)
        ans[name+'_q'] = q.copy()
    return ans


def eligible_pairs(fam, records, p):
    # Both source puzzles must be solved in a common stream. Never consult edited outcomes.
    good = records['old'][:,:,13:16].all(2) if fam == 'eqr' else records['old'][:,:,15]
    left = np.flatnonzero(p > np.arange(len(p)))
    valid = good[:,left] & good[:,p[left]]
    keep = valid.any(0)
    left = left[keep]
    return left, p[left], valid[:,keep]


def summarize(b, fam, seed, records):
    p = pairs(b)
    left, right, ok = eligible_pairs(fam, records, p)
    count = len(left)
    check(count > 0, 'No jointly eligible pairs')
    def pair_mean(z):
        return ((z[:,left].astype(float)+z[:,right])*ok).sum(0) / (2*ok.sum(0))
    fixed = {}
    stopped = {}
    for start, arm in BRANCH.items():
        correct, q = records[arm], records[arm+'_q']
        check(q.shape == correct.shape == (1 if fam=='trm' else 2, 1200, STEPS),
              'Invalid stepwise event dimensions')
        tau = np.where(q>0, np.arange(STEPS), STEPS-1).min(2)
        hit = np.take_along_axis(correct,tau[:,:,None],axis=2)[:,:,0]
        fixed[start] = pair_mean(correct[:,:,-1])
        stopped[start] = pair_mean(hit)
    row = dict(cohort=b, checkpoint=DISPLAY[fam]+' '+str(seed), n=count)
    def interval(values, name, date):
        rng = np.random.default_rng([date, int(hashlib.sha256(name.encode()).hexdigest()[:8],16)])
        ix = rng.integers(0, count, (10000, count))
        for col, v in values.items():
            draws = v[ix].mean(1)
            bounds = np.quantile(draws,[.025,.975]) if date==20261217 else np.percentile(draws,[2.5,97.5])
            for field, result in zip((col,col+'_lo',col+'_hi'), (v.mean(),*bounds)):
                row[field] = round(100*float(result),2)
    ck = b+'|'+DISPLAY[fam].replace('-','_')+'_seed'+str(seed)
    fixed.update(R_minus_F=fixed['R']-fixed['F'], R_minus_U=fixed['R']-fixed['U'],
                 U_minus_F=fixed['U']-fixed['F'])
    interval(fixed, 'final/'+ck+'|SWAP|L1|r16',20261211)
    for start, desc in zip('RUF',('own','partner','fresh')):
        interval({start+'_stop':stopped[start]}, ck+'k1'+desc+'s', 20261217)
    return row


def compare(b, fam, seed, events, row):
    with (ROOT/'data/sudoku_starts.csv').open() as f:
        ref, = [s for s in csv.DictReader(f) if s['cohort']==b and s['checkpoint']==row['checkpoint']]
    check(set(ref)==set(row),'Column mismatch')
    delta = {k:[float(ref[k]),row[k]] for k in ref if k not in ('cohort','checkpoint') and float(ref[k])!=row[k]}
    gold = load_events(b, fam, seed)
    diff = {k:int(np.count_nonzero(v!=gold[k])) for k,v in events.items()}
    return {'row':row, 'reference_vs_recomputed':delta, 'event_disagreements':diff,
            'row_match':not delta, 'event_match':not any(diff.values())}


def load_events(b, fam, seed):
    path = HERE/'reference.npz'
    check(sha(path)==PINS['reference_sha256'], 'Corrupt event archive')
    prefix = key(b,fam,seed)+'/'
    with np.load(path, allow_pickle=False) as src:
        return {k[len(prefix):]:src[k] for k in src.files if k.startswith(prefix)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('replay','check','run','rescore'))
    parser.add_argument('--cohort',choices=('b1','b2'),default='b1')
    parser.add_argument('--model',choices=tuple(FAMILY),default='trm')
    parser.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--source',type=Path,help='Sudoku-Extreme test.csv or all__inputs.npy')
    parser.add_argument('--ics',type=Path,help='Clean local checkout of the pinned ICS release')
    parser.add_argument('--checkpoint',type=Path,help='Directory containing config.json and model.safetensors')
    parser.add_argument('--out',type=Path,help='New output directory for run mode')
    parser.add_argument('--trace',type=Path,help='Local decodes.npz from run mode, for rescore')
    parser.add_argument('--device',choices=('cpu','cuda','mps'),default='cuda')
    a=parser.parse_args()
    b, fam, seed = a.cohort, a.model, a.seed
    if a.mode=='replay':
        events = load_events(b, fam, seed)
    else:
        check(a.source, 'Supply a local --source')
        if a.mode in ('run','check'):
            check(a.ics and a.checkpoint,'Supply --ics and --checkpoint')
            verify_sources(fam, seed, a.ics, a.checkpoint)
        x,y,ids = inputs(b,a.source)
        p = pairs(b)
        if a.mode=='check':
            print('Source files, checkpoint, 1200 originals, edits, exact solutions and swap map verified. No forward pass.')
            return
        if a.mode=='run':
            check(a.out and not a.out.exists(), 'Specify --out as a new directory')
            grid = inference(b,fam,seed,a.ics,a.checkpoint,a.device,x,p)
            a.out.mkdir(parents=True,exist_ok=False)
            np.savez_compressed(a.out/'decodes.npz',**grid,rows=ids,partner=p)
        else:
            check(a.trace, 'Supply --trace in rescore mode')
            with np.load(a.trace,allow_pickle=False) as tr:
                check(np.array_equal(tr['rows'],ids) and np.array_equal(tr['partner'],p), 'Trace row order mismatch')
                grid = {k:tr[k] for k in tr.files if k in ('old',*BRANCH.values()) or k in
                        tuple(a+'_q' for a in ('old',*BRANCH.values()))}
        events = to_events(grid,y)
    report = compare(b,fam,seed,events,summarize(b,fam,seed,events))
    if a.mode in ('run','rescore'):
        for branch,v in grid.items():
            v=v[:,:,:STEPS]
            digest = hashlib.sha256(v.tobytes()).hexdigest()
            report.setdefault('raw_tensor_sha256', {})[branch]=digest
        report['all_tensor_hashes_match'] = report['raw_tensor_sha256']==PINS['tensors'][key(b,fam,seed)]
    if a.mode=='run':
        import torch
        report['environment']={'torch':str(torch.__version__), 'device':a.device,
            'gpu':torch.cuda.get_device_name(0) if a.device=='cuda' else None,
            'numpy':np.__version__, 'python':sys.version.split()[0]}
        (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not report['row_match'] or not report['event_match'] or not report.get('all_tensor_hashes_match',True):
        raise SystemExit('Reference mismatch. Inspect the row and event comparisons, and tensor hashes if available.')

if __name__=='__main__':
    main()
