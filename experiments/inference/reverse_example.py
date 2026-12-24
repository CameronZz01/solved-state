"""Replay the fixed-target Sudoku comparison for ICS-TRM seed 2. See README.md."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .sudoku_row import BATCH, ROOT, STEPS, check, task, verify_sources
else:
    from sudoku_row import BATCH, ROOT, STEPS, check, task, verify_sources

LEVELS = (1, 4, 16)
# SHA-256 of the archived uint8 grids at update 16, including placeholder rows.
# Axis order: target, branch (F, A1, R1, A4, R4, A16, R16), cell.
GRID_SHA = {
    'b1': '975c9ae2d06e5d9a99b446b416d966918011983b8fae25cb76b805d8635d836f',
    'b2': '6c1b8e6c9d5b7ff47c12b2c459f338065114fc843aeea50d051b35336021c66e',
}


def design(cohort):
    """Reconstruct source availability in manifest order before examining outcomes."""
    records = [r for r in task.read_manifest() if r['cohort'] == cohort]
    check([int(r['index']) for r in records] == list(range(task.N)), 'Manifest order')
    depth = np.array([int(r['depth']) for r in records])
    check(all(len(r['edits'].split()) == k for r, k in zip(records, depth)), 'Edit depth')
    valid = depth[:, None] >= LEVELS
    with np.load(ROOT / 'data/source19_units.npz', allow_pickle=False) as z:
        check(np.array_equal(valid, z[cohort + '_valid']), 'Availability differs from recipes')
        # The swap map is a second row-order check only. P1 does not select pairs.
        swap = task.swap_indices(depth)
        check(np.array_equal(np.where(swap < 0, np.arange(task.N), swap),
                             z[cohort + '_original']), 'Row alignment')
        good = z[cohort + '_trm_seed2_reverse_good']
        codes = z[cohort + '_trm_seed2_p1']
    check(good.shape == (task.N, 1, 3) and good.dtype == bool, 'Source indicators')
    check(codes.shape == (task.N, 1, 4) and np.isin(codes, (0, 1, 2)).all(), 'Outcomes')
    check(not good[:, 0][~valid].any() and not codes[:, 0, 1:][~valid].any()
          and (codes[:, 0, 0] < 2).all(), 'Unexpected placeholder or fresh outcome')
    return records, valid, good[:, 0], codes[:, 0]


def paired_ci(cohort, delta):
    """Draw whole eligible targets in original order, keeping R1 and R16 paired."""
    name = f'{cohort}_trm_seed2/P1/1_16/ci'
    key = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([20261219, key])
    draws = []
    for _ in range(20):
        idx = rng.integers(len(delta), size=(500, len(delta)))
        draws.append(delta[idx].mean(axis=1) * 100)
    return np.percentile(np.concatenate(draws), (2.5, 97.5)).tolist()


def summarize(cohort, valid, good, codes):
    """TRM has exactly one stream. Every eligible target gets one vote."""
    eligible = valid & good
    report = dict(cohort=cohort, checkpoint='ICS-TRM 2', levels=list(LEVELS),
                  available=valid.sum(0).tolist(), solved=eligible.sum(0).tolist())
    for group, cols in [('1_16', [0, 2]), ('1_4_16', [0, 1, 2])]:
        keep = eligible[:, cols].all(axis=1)
        check(keep.any(), 'No eligible targets for ' + group)
        y = codes[keep]
        hits = {'F': y[:, 0] == 1}
        for i in cols:
            hits[f'R{LEVELS[i]}'] = y[:, i + 1] == 1
        panel = dict(n=len(y), correct={k: int(v.sum()) for k, v in hits.items()},
                     accuracy_pct={k: float(v.mean() * 100) for k, v in hits.items()})
        if group == '1_16':
            delta = hits['R16'].astype(int) - hits['R1'].astype(int)
            panel.update(R16_minus_R1_pp=float(delta.mean() * 100),
                         paired_95_ci_pp=paired_ci(cohort, delta))
        report[group] = panel
    return report


def reconstruct(records, valid, source):
    """Build [B, A1, A4, A16]. Put B in missing slots to preserve batch shape."""
    rows = [int(r['source_row']) for r in records]
    data = task.build(records, task.read_inputs(source, rows))
    x = data['inputs'][:, [0, *LEVELS]].copy()
    y = np.empty_like(x)
    for i in range(len(x)):
        y[i, 0] = task.solve_unique(x[i, 0])
        for j, k in enumerate(LEVELS, start=1):
            if valid[i, j - 1]:
                y[i, j] = task.solve_unique(x[i, j])
                conflicts = (x[i, 0] != 1) & (y[i, j] != x[i, 0])
                check(conflicts.sum() == k, 'Unexpected number of conflicting givens')
            else:
                x[i, j], y[i, j] = x[i, 0], y[i, 0]
    return data['rows'], x, y


def score(grids, y, valid):
    """Read all 81 cells at update 16. Source eligibility never uses target success."""
    check(grids.shape == (len(y), 7, 81) and grids.dtype == np.uint8 and grids.max() <= 10,
          'Expected uint8 predictions [target, branch, cell]')
    src, ret = grids[:, 1::2], grids[:, 2::2]
    good = valid & (src == y[:, 1:]).all(-1)
    codes = np.zeros((len(y), 4), np.uint8)
    codes[:, 0] = (grids[:, 0] == y[:, 0]).all(-1)
    correct = (ret == y[:, :1]).all(-1)
    retained = (ret == y[:, 1:]).all(-1)
    codes[:, 1:] = np.where(valid, correct + 2 * retained, 0)
    return good, codes


def intervene(x, ics, checkpoint):
    """Optional CUDA path for the pinned ICS implementation. No labels enter this function."""
    import torch
    check(torch.cuda.is_available(), 'CUDA required for run')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    sys.path.insert(0, str(ics.resolve()))
    from ics.trm.model import load_trm
    check(Path(sys.modules[load_trm.__module__].__file__).resolve().is_relative_to(ics.resolve()),
          'Unexpected ICS import')
    net = load_trm(checkpoint, device='cuda', dtype='float32')
    check(net.inner.forward_dtype == torch.float32 and not net.training, 'Unexpected model mode')

    def roll(board, state, depth):
        high, low = (z.clone() for z in state)
        ids = torch.zeros(len(board), device='cuda', dtype=torch.int32)
        for t in range(1, depth + 1):
            high, low, logits, _ = net.segment(high, low, board, ids)
            if t == STEPS:
                decoded = logits.float().argmax(-1).to(torch.uint8).cpu().numpy()
        return (high, low), decoded

    grids = np.empty((len(x), 7, 81), dtype=np.uint8)
    with torch.inference_mode():
        for start in range(0, len(x), BATCH):
            sl = slice(start, start + BATCH)
            boards = [torch.from_numpy(np.ascontiguousarray(x[sl, j], dtype=np.int32)).to('cuda')
                      for j in range(4)]
            target = boards[0]
            # F is computed once. Each source gets its own native initialization.
            _, grids[sl, 0] = roll(target, net.initial_state(len(target)), 32)
            for j, variant in enumerate(boards[1:], start=1):
                state, grids[sl, 2*j-1] = roll(variant, net.initial_state(len(target)), STEPS)
                _, grids[sl, 2*j] = roll(target, state, 32)
    return grids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('replay', 'check', 'run', 'rescore'))
    parser.add_argument('--cohort', choices=tuple(GRID_SHA), default='b1')
    parser.add_argument('--source', type=Path, help='Local test.csv or all__inputs.npy')
    parser.add_argument('--ics', type=Path, help='Pinned ICS checkout')
    parser.add_argument('--checkpoint', type=Path, help='ICS-TRM seed 2 checkpoint directory')
    parser.add_argument('--out', type=Path, help='New directory for run')
    parser.add_argument('--trace', type=Path, help='Local reverse16.npz for rescore')
    args = parser.parse_args()
    c = args.cohort
    records, valid, ref_good, ref_codes = design(c)
    if args.mode == 'replay':
        print(json.dumps(summarize(c, valid, ref_good, ref_codes), indent=2))
        return
    check(args.source, 'Supply --source')
    if args.mode in ('check', 'run'):
        check(args.ics and args.checkpoint, 'Supply --ics and --checkpoint')
        verify_sources('trm', 2, args.ics, args.checkpoint)
    if args.mode == 'run':
        check(args.out and not args.out.exists(), 'Supply an unused --out directory')
    if args.mode == 'rescore':
        check(args.trace and args.trace.is_file(), 'Supply --trace')
    rows, x, y = reconstruct(records, valid, args.source)
    if args.mode == 'check':
        print(c, 'ICS files and checkpoint verified. Unique target and variant solutions:',
              int(len(rows) + valid.sum()), 'No forward pass.')
        return
    if args.mode == 'run':
        grids = intervene(x, args.ics, args.checkpoint)
        args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.out / 'reverse16.npz', rows=rows, grids=grids)
    else:
        with np.load(args.trace, allow_pickle=False) as tr:
            check(np.array_equal(rows, tr['rows']), 'Trace row order')
            grids = tr['grids']
    good, codes = score(grids, y, valid)
    report = summarize(c, valid, good, codes)
    diff = dict(source_flags=int(np.count_nonzero(good != ref_good)),
                outcome_codes=int(np.count_nonzero(codes != ref_codes)))
    digest = hashlib.sha256(grids.tobytes()).hexdigest()
    report.update(disagreements=diff, grid_sha256=digest, grid_match=digest == GRID_SHA[c])
    output = json.dumps(report, indent=2)
    print(output)
    if args.mode == 'run':
        (args.out / 'summary.json').write_text(output + '\n')
    if any(diff.values()) or not report['grid_match']:
        raise SystemExit('Mismatch with archived update-16 predictions or events.')


if __name__ == '__main__':
    main()
