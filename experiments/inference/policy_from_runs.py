"""Recompute the sixteen-edit policy comparison from public Sudoku inputs and two ICS-EqR 2 forward runs.

No archived outcomes enter the calculation. With --compare, verify the raw
tensors, compact event records and policy totals after writing the new TeX.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

from forward16 import ARMS, SCHEMA, inputs, verify_trace
from sudoku_row import ROOT, STEPS, check


def read_run(path, rows, reached):
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == set(SCHEMA), 'Unexpected prediction fields')
        run = dict(z)
    for key, (shape, dtype) in SCHEMA.items():
        check(run[key].shape == shape and run[key].dtype == dtype, f'Invalid {key} array')
    for key, ref in [('rows', rows), ('reached_L16', reached)]:
        check(np.array_equal(run[key], ref), f'{key} disagrees with the public inputs')
    for arm in ARMS:
        check(run[arm].max() <= 10, f'Invalid {arm} token')
        check(np.isfinite(run[arm + '_q']).all(), f'Invalid {arm} scores')
    return run


def events(run, x, y, reached):
    # Source gate only. No partner or edited-outcome filter.
    solved = (run['old'][:, :, 13:16] == y[None, :, 0, None, :]).all((2, 3))
    keep = reached & solved.any(axis=0)
    check(keep.any(), 'No eligible puzzles')
    mask = solved[:, keep]
    clues = x[None, keep, 1, None, :]
    answer = y[None, keep, 1, None, :]
    source = y[None, keep, 0, :]
    result = {}
    for arm in ('warm', 'cold'):
        d = run[arm + '_L16'][:, keep]
        q = run[arm + '_L16_q'][:, keep]
        ok = (d == answer).all(-1)
        compatible = ((clues == 1) | (d == clues)).all(-1)
        check(not (ok & ~compatible).any(), 'Solution violates a current clue')
        # Compact record convention: zero-pad the nonqualifying stream, if any.
        result[arm] = dict(mask=mask, ok=ok & mask[..., None],
                           givens=compatible & mask[..., None],
                           old=(d[:, :, 0] == source).all(-1) & mask,
                           q=np.where(mask[..., None], q, 0))
    return result


def submit(ok, trigger, weights, minimum=1):
    """Return correct and cost totals in integer units of half a puzzle."""
    eligible = trigger[:, minimum-1:]
    t = np.where(eligible.any(1), eligible.argmax(1) + minimum, STEPS)
    return int(weights @ ok[np.arange(len(t)), t-1]), int(weights @ t)


def tune(ok, q, weights, budget):
    """Enumerate shared strict cutoffs and minimum depths within the fresh budget."""
    best = None
    # No trajectory can cost less than the minimum. For a fixed minimum,
    # increasing the threshold can only increase or preserve cost.
    for m in range(1, budget // int(weights.sum()) + 1):
        levels = np.unique(q[:, m-1:-1])  # submission at the cap is mandatory
        for cutoff in np.r_[-np.inf, levels]:
            hits, cost = submit(ok, q > cutoff, weights, m)
            if cost > budget:
                break
            if best is None or (hits, -cost) > (best[0], -best[1]):
                best = hits, cost, m, float(cutoff) if np.isfinite(cutoff) else '-inf'
    check(best is not None, 'No feasible score rule')
    return best


def first_hits(ok, weights):
    """Count trajectories by first correct step in half-puzzle units, then misses."""
    h = np.where(ok.any(1), ok.argmax(1) + 1, STEPS + 1)
    return np.bincount(np.repeat(h, weights), minlength=STEPS + 2)[1:].tolist()


def ideal(counts, budget):
    """Buy the earliest hits first, permitting free skips and fractional credit."""
    remaining, hits = budget, Fraction(0)
    for t, n in enumerate(counts[:-1], 1):
        spend = min(remaining, t * n)
        hits += Fraction(spend, t)
        remaining -= spend
    # Independent check by the closed-form bound, with exact arithmetic.
    bounds = [Fraction(sum(counts[:-1]))]
    for k in range(1, STEPS + 1):
        surplus = sum((k-t)*n for t, n in enumerate(counts[:k-1], 1))
        bounds.append(Fraction(budget + surplus, k))
    check(hits == min(bounds), 'First-hit allocation and bound disagree')
    return hits, budget - remaining


def summarize(records):
    mask = records['warm']['mask']
    w = 2 // mask.sum(0)[np.nonzero(mask)[1]]
    den = int(w.sum())
    check(den == 2 * mask.shape[1], 'Unequal puzzle weights')
    info = dict(eligible_puzzles=den//2, eligible_streams=len(w))
    rules = {}
    for arm, name in [('warm', 'Reuse'), ('cold', 'Fresh')]:
        r = records[arm]
        ok, q, givens = (r[k][mask] for k in ('ok', 'q', 'givens'))
        rules[name + ', fixed depth'] = int(w @ ok[:, -1]), STEPS * den
        rules[name + ', score'] = submit(ok, q > 0, w)
        rules[name + ', score + clues'] = submit(ok, (q > 0) & givens, w)
        counts = first_hits(ok, w)
        info[arm] = dict(first_hit_puzzles_steps_1_to_16=[v/2 for v in counts[:-1]],
                         never_correct_puzzles=counts[-1]/2,
                         coverage_pct=100 * sum(counts[:-1]) / den)
        if arm == 'warm':
            reuse = ok, q, counts
    budget = rules['Fresh, score'][1]
    ok, q, counts = reuse
    hits, cost, minimum, cutoff = tune(ok, q, w, budget)
    info['tuned_rule'] = dict(minimum_step=minimum, strict_cutoff=cutoff)
    rules['Tuned score rule'] = hits, cost
    rules['Ideal timing'] = ideal(counts, budget)
    check(hits <= rules['Ideal timing'][0], 'Score rule exceeds timing bound')
    info['rules'] = {key: dict(accuracy_pct=float(100 * h / den), mean_steps=c / den)
                     for key, (h, c) in rules.items()}
    return info


def render(a, b):
    header = [r'\begingroup\footnotesize\setlength{\tabcolsep}{1.9pt}\renewcommand{\arraystretch}{1.1}',
              r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule',
              ''.join(r'&\multicolumn{2}{c}{%d puzzles}' % r['eligible_puzzles'] for r in (a, b)) + r'\\',
              r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}Start and rule & Acc. & Steps & Acc. & Steps\\\midrule']
    lines = list(header)
    for key in ('Reuse, fixed depth', 'Fresh, fixed depth', 'Reuse, score', 'Reuse, score + clues',
                'Fresh, score', 'Tuned score rule', 'Ideal timing'):
        if key == 'Tuned score rule':
            lines.extend([r'\midrule', r'\multicolumn{5}{l}{Reuse under the fresh budget}\\'])
        values = [r['rules'][key][field] for r in (a, b) for field in ('accuracy_pct', 'mean_steps')]
        lines.append(' & '.join([key, *(f'{v:.2f}' for v in values)]) + r'\\')
    lines.append(r'\bottomrule\end{tabular*}\endgroup')
    return '\n'.join(lines) + '\n'


def compare(runs, compact, reports):
    for b, run in runs.items():
        verify_trace(b, run)
    with np.load(ROOT / 'data/stopping.npz', allow_pickle=False) as archive:
        for b, records in compact.items():
            for arm, arrays in records.items():
                for key, actual in arrays.items():
                    field = f'{b}|ICS_EqR_seed2|16|{arm}|{key}'
                    ref = archive[field]
                    check(actual.dtype == ref.dtype and actual.shape == ref.shape
                          and actual.tobytes() == ref.tobytes(), f'Record mismatch: {field}')
    check_reference(reports)
    print('Both raw traces, 20 compact records and policy totals match.', file=sys.stderr)


def check_reference(reports):
    ref = json.loads(Path(__file__).with_name('policy16_reference.json').read_text())
    check(ref == reports, 'Policy results differ from the reference')


def replay():
    from sudoku_row import task
    manifest = task.read_manifest()
    reports = {}
    with np.load(ROOT / 'data/stopping.npz', allow_pickle=False) as archive:
        for b in ('b1', 'b2'):
            rows = [r for r in manifest if r['cohort'] == b]
            reached = sum(int(r['depth']) >= 16 for r in rows)
            records = {arm: {k: archive[f'{b}|ICS_EqR_seed2|16|{arm}|{k}']
                             for k in ('mask', 'ok', 'q', 'old', 'givens')}
                       for arm in ('warm', 'cold')}
            check(np.array_equal(records['warm']['mask'], records['cold']['mask']),
                  'Different stream eligibility across starts')
            reports[b] = dict(source_puzzles=len(rows), reached_L16=reached, **summarize(records))
    check_reference(reports)
    print(render(reports['b1'], reports['b2']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Check archived sixteen-edit policy results')
    for arg in ('source', 'b1', 'b2', 'out'):
        parser.add_argument('--' + arg, type=Path)
    parser.add_argument('--compare', action='store_true', help='Verify against the supplied references')
    args = parser.parse_args()
    paths = (args.source, args.b1, args.b2, args.out)
    if args.replay:
        if any(paths) or args.compare:
            parser.error('--replay takes no other options')
        return replay()
    if not all(paths):
        parser.error('Supply --source, --b1, --b2 and --out, or use --replay')
    check(not args.out.exists(), 'Use a new output file')
    runs, compact, reports = {}, {}, {}
    for b in ('b1', 'b2'):
        x, y, rows, reached = inputs(b, args.source)
        runs[b] = read_run(getattr(args, b), rows, reached)
        compact[b] = events(runs[b], x, y, reached)
        reports[b] = dict(source_puzzles=len(rows), reached_L16=int(reached.sum()),
                          **summarize(compact[b]))
    with args.out.open('x', encoding='utf-8', newline='\n') as f:
        f.write(render(reports['b1'], reports['b2']))
    print(json.dumps(reports, indent=2, allow_nan=False), flush=True)
    if args.compare:
        compare(runs, compact, reports)


if __name__ == '__main__':
    main()
