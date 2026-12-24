"""Run ICS-EqR 2 on the old Sudoku and the two starts after sixteen edits.

Only the 16-step prefixes used by the timing comparison are needed. No model
sees a solution or eligibility mask. Output grids are local evaluation data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sudoku_row import BATCH, DATES, FAMILY, STEPS, check, task, verify_sources

SEED = 2
ARMS = ('old', 'warm_L16', 'cold_L16')
N = task.N
SHAPE = (2, N, STEPS)
SCHEMA = {
    'rows': ((N,), np.int64),
    'reached_L16': ((N,), np.bool_),
    **{arm: ((*SHAPE, 81), np.uint8) for arm in ARMS},
    **{arm+'_q': (SHAPE, np.float32) for arm in ARMS},
}


def inputs(b, source):
    """Return puzzles and unique answers [row, old/target, cell], row IDs and reachability."""
    records = [r for r in task.read_manifest() if r['cohort'] == b]
    boards = task.read_inputs(source, [int(r['source_row']) for r in records])
    data = task.build(records, boards)
    reached = data['reached_L16']
    check(int(reached.sum()) == {'b1': 495, 'b2': 492}[b], 'Wrong level-16 count')
    # Preserve the original batch shape, order and random draws. For rows whose
    # chain ends earlier, run the one-edit placeholder and exclude it at scoring.
    x = data['inputs'][:, :2].copy()
    x[reached, 1] = data['inputs'][reached, 16]
    changes = (x[:, 0] != x[:, 1]).sum(-1)
    check(np.array_equal(changes, np.where(reached, 16, 1)), 'Incorrect edit count')
    y = np.array([[task.solve_unique(grid) for grid in pair] for pair in x], dtype=np.uint8)
    check(np.all(np.any(y[:, 0] != y[:, 1], axis=-1)), 'Unchanged solution')
    return x, y, data['rows'], reached


def verify_trace(b, trace):
    """Compare every decoded token and raw score, including ineligible rows."""
    ref = json.loads(Path(__file__).with_name('forward16_pins.json').read_text())[b]
    check(set(trace) == set(ref) == set(SCHEMA), 'Unexpected trace keys')
    for name, (shape, dtype) in SCHEMA.items():
        a = trace[name]
        check(a.shape == shape and a.dtype == dtype, 'Wrong shape or dtype for '+name)
        check(hashlib.sha256(a.tobytes()).hexdigest() == ref[name], 'Digest mismatch for '+name)


def run(b, ics, checkpoint, device, x):
    import torch
    if device == 'cuda':
        check(torch.cuda.is_available(), 'CUDA unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    sys.path.insert(0, str(ics.resolve()))
    from ics_baselines.eqr.model import load_eqr
    check(Path(sys.modules[load_eqr.__module__].__file__).resolve()
          == (ics/'ics_baselines/eqr/model.py').resolve(), 'Unexpected ICS import')
    net = load_eqr(checkpoint, device=device, dtype='bfloat16')
    check(net.inner.forward_dtype == torch.bfloat16 and not net.training, 'Unexpected model mode')
    dev = torch.device(device)
    grid = {k: np.empty(shape, dtype) for k, (shape, dtype) in SCHEMA.items()
            if k not in ('rows', 'reached_L16')}

    def generator(stream, batch, stage):
        seq = np.random.SeedSequence([DATES[b], FAMILY['eqr'], SEED, stream, batch, stage])
        seed = int(seq.generate_state(1, np.uint64)[0]) & (2**63 - 1)
        return torch.Generator(device=dev).manual_seed(seed)

    def rollout(arm, stream, sl, board, initial, rng):
        high, low = (z.clone() for z in initial)
        for step in range(STEPS):
            high, low, logits, q = net.step(high, low, board, rng)
            grid[arm][stream, sl, step] = logits.float().argmax(-1).to(torch.uint8).cpu().numpy()
            grid[arm+'_q'][stream, sl, step] = q.float().cpu().numpy()
        return high, low

    with torch.inference_mode():
        for batch, offset in enumerate(range(0, N, BATCH)):
            sl = slice(offset, offset+BATCH)
            old, target = [torch.from_numpy(np.ascontiguousarray(x[sl, k], dtype=np.int32)).to(dev)
                           for k in (0, 1)]
            for stream in range(2):
                # Stage 1 is a single stream for initialization and the old solve.
                rng = generator(stream, batch, 1)
                saved = rollout('old', stream, sl, old, net.initial_state(len(old), rng), rng)
                fresh = net.initial_state(len(old), generator(stream, batch, 2))
                # Reset stage 3 for each arm to match the two post-edit noise sequences.
                for arm, state in [('warm_L16', saved), ('cold_L16', fresh)]:
                    rollout(arm, stream, sl, target, state, generator(stream, batch, 3))
            print(f'{b} completed {min(offset+BATCH, N)}/{N} rows', flush=True)
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('--cohort', choices=tuple(DATES), required=True)
    parser.add_argument('--source', type=Path, required=True, help='test.csv or all__inputs.npy')
    parser.add_argument('--ics', type=Path, required=True, help='Pinned ICS checkout')
    parser.add_argument('--checkpoint', type=Path, required=True, help='ICS eqr/sudoku/seed2 directory')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--out', type=Path, help='New directory for run mode')
    a = parser.parse_args()
    if a.mode == 'run':
        check(a.out and not a.out.exists(), 'Specify --out as a new directory')
    verify_sources('eqr', SEED, a.ics, a.checkpoint)
    x, y, rows, reached = inputs(a.cohort, a.source)
    if a.mode == 'check':
        print(f'Checked ICS, checkpoint, {N} originals, {reached.sum()} sixteen-edit inputs, '
              'one-edit placeholders and unique solutions. No forward pass.')
        return

    grid = run(a.cohort, a.ics, a.checkpoint, a.device, x)
    grid.update(rows=rows, reached_L16=reached)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(a.out/'decodes.npz', **grid)
    # Score the source independently in each stream. No partner requirement.
    eligible = reached[None, :] & (grid['old'][:, :, 13:16] == y[None, :, 0, None]).all((2, 3))
    import torch
    report = {
        'cohort': a.cohort, 'checkpoint': 'ICS-EqR 2', 'reached_L16': int(reached.sum()),
        'eligible_puzzles': int(eligible.any(0).sum()), 'eligible_by_stream': eligible.sum(1).tolist(),
        'raw_tensor_sha256': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in grid.items()},
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__,
                        'torch': str(torch.__version__), 'device': a.device,
                        'gpu': torch.cuda.get_device_name(0) if a.device == 'cuda' else None},
    }
    try:
        verify_trace(a.cohort, grid)
        report['all_tensor_hashes_match'] = True
    except ValueError as error:
        report.update(all_tensor_hashes_match=False, mismatch=str(error))
    text = json.dumps(report, indent=2)
    (a.out/'summary.json').write_text(text+'\n')
    print(text)
    if not report['all_tensor_hashes_match']:
        raise SystemExit('Reference mismatch. Inspect the saved trace and summary.')


if __name__ == '__main__':
    main()
