"""Run one external checkpoint on a reconstructed Sudoku cohort."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

TRM = ('GAR', 'gaoxin', 'jgalego')
EQR = ('eqr2077', 'eqr2177', 'eqr2277')
SEEDS = {'b1': (2026120511, 2026120512), 'b2': (2026121411, 2026121412)}
INPUTS = {
    'b1': ('sudoku_single_clue.npz', '9fbda911018aad8b23697c609af2c042d6bc90fdde578f06bea2e28e94f2c8aa'),
    'b2': ('sudoku_single_clue_b2.npz', 'b61f9a8a425bc9d444c200b55063746ec7499a2c26ca1318bfd784f7f4016bc9'),
}


def inputs(folder, cohort):
    filename, expected = INPUTS[cohort]
    with np.load(folder / filename, allow_pickle=False) as f:
        rows, old, new = (f[k] for k in ('rows', 'inputs_old', 'inputs_new'))
    if old.shape != new.shape or old.shape != (1200, 81) or rows.shape != (1200,):
        raise ValueError('Unexpected cohort dimensions')
    if hashlib.sha256(rows.tobytes() + old.tobytes() + new.tobytes()).hexdigest() != expected:
        raise ValueError('Unexpected puzzle order or content')
    return rows, old, new


def batch_seed(cohort, stream, batch):
    return SEEDS[cohort][stream] + 1000 * (batch % 10) + 30000 * (batch // 10)


@torch.inference_mode()
def paired(model, old, new, seed):
    """Capture the first positive source state per row. H=0 marks excluded rows."""
    device = old.device
    out = {}

    def reset(offset):
        torch.manual_seed(seed + offset)
        if device.type == 'mps':
            torch.mps.manual_seed(seed + offset)

    def rng():
        if device.type == 'mps':
            return torch.mps.get_rng_state()
        if device.type == 'cuda':
            return torch.cuda.get_rng_state(device)
        return torch.get_rng_state()

    def run(arm, x, start, length):
        state = tuple(z.clone() for z in start)
        boards, scores, history = [], [], []
        capture = torch.zeros(len(x), device=device, dtype=torch.int32)
        held = None
        if arm != 'old':
            reset(10000)
        for t in range(1, length + 1):
            state, grid, q = model.step(x, state)
            history.append(rng())
            if grid.shape != x.shape or q.shape != (len(x),):
                raise ValueError('Unexpected model output dimensions')
            if arm == 'old':
                hit = (capture == 0) & (q > 0)
                capture += hit.to(torch.int32) * t
                take = hit | ((capture == 0) & (t == length))
                if held is None:
                    held = tuple(z.clone() for z in state)
                else:
                    held = tuple(
                        torch.where(take[:, None, None], z, prev)
                        for z, prev in zip(state, held, strict=True)
                    )
            boards.append(grid.to(torch.uint8))
            scores.append(q.float())
        out[arm] = torch.stack(boards, 1).cpu().numpy()
        out[arm + '_q'] = torch.stack(scores, 1).cpu().numpy()
        if not np.isfinite(out[arm + '_q']).all():
            raise ValueError('Nonfinite scores')
        if arm == 'old':
            out['H'] = capture.cpu().numpy().astype(np.int16)
            if not all(torch.isfinite(z).all().item() for z in held):
                raise ValueError('Nonfinite retained state')
        return held, torch.stack(history)

    reset(0)
    retained, _ = run('old', old, model.initial(old), 16)
    reset(20000)
    cold = model.initial(new)
    _, stream = run('R_H', new, retained, 32)
    _, fresh = run('F', new, cold, 32)
    _, control = run('C_H', old, retained, 1)
    if not torch.equal(stream, fresh) or not torch.equal(stream[:1], control):
        raise ValueError('Unmatched post-edit random streams')
    return out


def combine(parts, method):
    return {k: method([part[k] for part in parts]) for k in parts[0]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=TRM + EQR)
    parser.add_argument('--cohort', required=True, choices=SEEDS)
    parser.add_argument('--code', required=True, type=Path, help='ICS or EqR checkout')
    parser.add_argument('--weights', required=True, type=Path, help='Checkpoint repository root')
    parser.add_argument('--data', required=True, type=Path, help='Reconstructed single-clue archives')
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='mps')
    parser.add_argument('--out', type=Path)
    parser.add_argument(
        '--check', action='store_true', help='Verify inputs and load on CPU without running'
    )
    args = parser.parse_args()
    if not args.check:
        if not args.out:
            parser.error('Supply --out for a forward run')
        target = args.out / f'{args.model}_{args.cohort}.npz'
        if target.exists():
            parser.error('Output already exists')
    device = 'cpu' if args.check else args.device
    if device == 'mps' and os.getenv('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
        parser.error('Disable MPS fallback')
    torch.set_num_threads(2)
    rows, old, new = inputs(args.data, args.cohort)
    if args.model in TRM:
        from .trm import load
    else:
        from .eqr import load
    model = load(args.model, args.code, args.weights, device)
    if args.check:
        print('Verified', args.model, args.cohort, len(rows), 'rows')
        return
    runs = []
    for stream in range(1 if args.model in TRM else 2):
        chunks = []
        for batch, i in enumerate(range(0, len(rows), 64)):
            x, y = (torch.tensor(a[i : i + 64], device=device, dtype=torch.int32) for a in (old, new))
            chunks.append(paired(model, x, y, batch_seed(args.cohort, stream, batch)))
        runs.append(combine(chunks, np.concatenate))
    args.out.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as f:
        np.savez(f, **combine(runs, np.stack), rows=rows)
    print(target)


if __name__ == '__main__':
    main()
