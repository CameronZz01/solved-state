"""Rebuild the two Sudoku cohorts from a local Sudoku-Extreme test split."""

from pathlib import Path
import argparse
import csv
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'sudoku_edits.csv'
HASHFILE = HERE / 'sudoku_edits.sha256'
COUNTS = HERE / 'search_counts.npz'
COUNTS_SHA = '62c1f9a7e265b0d60de66f4f48fa8b95f3d3379e8ab86f8c39724b411fb5bf3f'
LEVELS = (1, 2, 4, 8, 16)
BLOCK_SIZE = 64
N = 1200


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype=np.uint8).tobytes(order='C')).hexdigest()


def donor_indices(n=N):
    return np.concatenate(
        [np.roll(np.arange(i, min(i + BLOCK_SIZE, n)), -1) for i in range(0, n, BLOCK_SIZE)]
    )


def swap_indices(steps):
    """Pair adjacent rows within each block and 16-edit reachability group."""
    out = np.full(len(steps), -1, np.int64)
    for start in range(0, len(steps), BLOCK_SIZE):
        rows = np.arange(start, min(start + BLOCK_SIZE, len(steps)))
        for full in (False, True):
            group = rows[(steps[rows] == 16) == full]
            pairs = group[: (len(group) // 2) * 2].reshape(-1, 2)
            out[pairs[:, 0]], out[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
    return out


def read_manifest():
    check(
        hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == HASHFILE.read_text().split()[0],
        'Manifest SHA-256 mismatch',
    )
    with MANIFEST.open(encoding='ascii', newline='') as f:
        records = list(csv.DictReader(f))
    check(len(records) == N * 2, 'Unexpected manifest length')
    check(len({r['source_row'] for r in records}) == N * 2, 'Duplicate source row')
    return records


def read_inputs(source, rows, encoding='tokens'):
    """Read only the requested source rows, ignoring the answer column."""
    source = Path(source)
    if source.suffix.lower() == '.npy':
        arr = np.load(source, mmap_mode='r', allow_pickle=False)
        check(
            arr.dtype.kind in 'ui' and arr.shape[1:] in ((81,), (9, 9)),
            'Expected integer input array [n,81] or [n,9,9]',
        )
        selected = arr[rows].reshape(-1, 81).astype(np.int64)
        if encoding == 'digits':
            selected += 1
        check(selected.min() >= 1 and selected.max() <= 10, 'Invalid input encoding')
        return selected.astype(np.uint8)
    check(source.suffix.lower() == '.csv', 'Expected .csv or .npy')
    wanted = {row: k for k, row in enumerate(rows)}
    boards = np.zeros((len(rows), 81), dtype=np.uint8)
    with source.open(encoding='utf-8-sig', newline='') as f:
        rdr = csv.reader(f)
        qcol = next(rdr).index('question')
        for idx, row in enumerate(rdr):
            if idx in wanted:
                q = row[qcol].strip().replace('.', '0')
                check(len(q) == 81 and all('0' <= x <= '9' for x in q), f'Malformed question at row {idx}')
                boards[wanted[idx]] = np.frombuffer(q.encode('ascii'), np.uint8) - 47
    check(boards.min() > 0, 'One or more source rows missing')
    return boards


# Sudoku exact cover. An assignment covers its cell, row-digit, column-digit and
# box-digit constraints. Integers encode sets of assignments or remaining columns.
def constraints():
    candidates = [0] * 324
    covers, conflicts = [], []
    for cell in range(81):
        r, c = divmod(cell, 9)
        for d in range(9):
            cols = (cell, 81 + r * 9 + d, 162 + c * 9 + d, 243 + ((r // 3) * 3 + c // 3) * 9 + d)
            covers.append(sum(1 << k for k in cols))
            for k in cols:
                candidates[k] |= 1 << (9 * cell + d)
    for cover in covers:
        exclude = 0
        while cover:
            bit = cover & -cover
            exclude |= candidates[bit.bit_length() - 1]
            cover ^= bit
        conflicts.append(exclude)
    return candidates, covers, conflicts


CANDIDATES, COVERS, CONFLICTS = constraints()


def solve_unique(tokens):
    """Return a solution in 1..10 input-token space, rejecting 0 or >1 solutions."""
    remaining = (1 << 324) - 1
    choices = (1 << 729) - 1
    assignments = []
    for pos, token in enumerate(tokens.tolist()):
        if token == 1:
            continue
        a = 9 * pos + token - 2
        check((1 << a) & choices, 'Contradictory givens')
        choices &= ~CONFLICTS[a]
        remaining &= ~COVERS[a]
        assignments.append(a)
    solution = None

    def search(cols, avail):
        nonlocal solution
        if not cols:
            check(solution is None, 'Multiple solutions')
            solution = [0] * 81
            for a in assignments:
                solution[a // 9] = a % 9 + 2
            return
        n, todo, best = 10, cols, 0
        while todo:
            bit = todo & -todo
            todo ^= bit
            possible = CANDIDATES[bit.bit_length() - 1] & avail
            count = possible.bit_count()
            if not count:
                return
            if count < n:
                best, n = possible, count
                if n == 1:
                    break
        while best:
            bit = best & -best
            best ^= bit
            a = bit.bit_length() - 1
            assignments.append(a)
            search(cols & ~COVERS[a], avail & ~CONFLICTS[a])
            assignments.pop()

    search(remaining, choices)
    check(solution is not None, 'No solution')
    return solution


def build(records, boards, solve=False):
    b = records[0]['cohort']
    n = len(records)
    check(n == N and boards.shape == (n, 81), 'Cohort dimensions')
    rows = np.array([int(r['source_row']) for r in records], dtype=np.int64)
    steps = np.array([int(r['depth']) for r in records], dtype=np.int16)
    partner = np.array([int(r['swap_index']) for r in records], dtype=np.int64)
    donor = np.array([int(r['donor_index']) for r in records], dtype=np.int64)
    check(np.array_equal(donor, donor_indices(n)), 'Donor mismatch')
    check(np.array_equal(partner, swap_indices(steps)), "Swap map mismatch")
    valid = partner != -1
    p = np.where(valid, partner, np.arange(n))
    check(
        ((p >= 0) & (p < n)).all()
        and ((p == np.arange(n)) == ~valid).all()
        and np.array_equal(p[p], np.arange(n)),
        'Non-reciprocal swap',
    )
    check(
        (p // 64 == np.arange(n) // 64).all() and ((steps == 16) == (steps[p] == 16)).all(),
        'Swap violates block or chain stratum',
    )
    x = np.zeros((n, 17, 81), dtype=np.uint8)
    x[:, 0] = boards
    cells = np.full((n, 16), -1, np.int16)
    before = np.full((n, 16), -1, np.int8)
    after = before.copy()
    for i, r in enumerate(records):
        check(int(r['index']) == i and r['cohort'] == b, 'Manifest order')
        check(digest(x[i, 0]) == r['source_sha256'], f'Source mismatch for {b} row {rows[i]}')
        edits = [tuple(map(int, term.split('='))) for term in r['edits'].split()]
        n_edits = int(steps[i])
        check(
            1 <= len(edits) == n_edits <= 16 and len({c for c, d in edits}) == n_edits, 'Bad edit sequence'
        )
        for k, (c, d) in enumerate(edits):
            check(0 <= c < 81 and 1 <= d <= 9 and x[i, 0, c] not in (1, d + 1), 'Invalid replacement')
            x[i, k + 1] = x[i, k]
            x[i, k + 1, c] = d + 1
            cells[i, k], before[i, k], after[i, k] = c, x[i, 0, c] - 1, d
        check(
            digest(x[i, 1 : n_edits + 1]) == r['edits_sha256'],
            f'Edited puzzle mismatch for {b} row {rows[i]}',
        )
    data = dict(
        rows=rows,
        inputs=x,
        steps_reached=steps,
        cells=cells,
        old_digits=before,
        new_digits=after,
        swap_index=partner,
        swap_valid=valid,
        foreign_index=donor,
    )
    for k in LEVELS:
        data['reached_L' + str(k)] = steps >= k
    if solve:
        labels = np.zeros_like(x)
        changed = np.full((n, 17), -1, dtype=np.int16)
        for i, depth in enumerate(steps):
            for k in range(int(depth) + 1):
                labels[i, k] = solve_unique(x[i, k])
                changed[i, k] = np.count_nonzero((x[i, 0] == 1) & (labels[i, k] != labels[i, 0]))
        data.update(labels=labels, must_change_blanks=changed)
    return data


def reconstruct(source, solve=False, encoding='tokens'):
    records = read_manifest()
    boards = read_inputs(source, [int(r['source_row']) for r in records], encoding)
    for i, b in enumerate(('b1', 'b2')):
        sl = slice(i * N, (i + 1) * N)
        check(records[i * N]['cohort'] == b, 'Cohort mismatch')
        yield b, build(records[sl], boards[sl], solve)


def single(data, b, counts):
    x, labels = data['inputs'], data.get('labels')
    if labels is None:
        labels = np.array([[solve_unique(board) for board in pair] for pair in x[:, :2]], dtype=np.uint8)
    changed = ((x[:, 0] == 1) & (labels[:, 0] != labels[:, 1])).sum(1)
    return dict(
        rows=data['rows'],
        inputs_old=x[:, 0],
        labels_old=labels[:, 0],
        inputs_new=x[:, 1],
        labels_new=labels[:, 1],
        edit_cell=data['cells'][:, 0],
        old_digit=data['old_digits'][:, 0],
        new_digit=data['new_digits'][:, 0],
        must_change_blanks=changed.astype(np.int16),
        stratum=counts[b + '_stratum'],
        attempts=counts[b + '_attempts'],
    )


def chain(data, b, counts):
    fields = (
        'rows',
        'inputs',
        'labels',
        'cells',
        'old_digits',
        'new_digits',
        'steps_reached',
        'must_change_blanks',
    )
    arrays = {k: data[k] for k in fields}
    for k in ('attempts', 'contradictions', 'multi_solution'):
        arrays[k] = counts[b + '_chain_' + k]
    for level in LEVELS:
        key = 'reached_L' + str(level)
        arrays[key] = data[key]
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='test.csv or test inputs in NPY format')
    parser.add_argument('--encoding', choices=['tokens', 'digits'], default='tokens', help='NPY only')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--single', action='store_true', help='Solve originals and one-clue edits')
    mode.add_argument(
        '--solve', action='store_true', help='Solve every reachable edit and write all five archives'
    )
    parser.add_argument('--out', type=Path, help='Optional directory for locally reconstructed data')
    a = parser.parse_args()
    if a.out and not (a.single or a.solve):
        parser.error('--out requires --single or --solve')
    check(hashlib.sha256(COUNTS.read_bytes()).hexdigest() == COUNTS_SHA, 'Search metadata mismatch')

    def write(name, arrays):
        if a.out:
            with (a.out / name).open('xb') as f:
                np.savez_compressed(f, **arrays)

    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        targets = ['sudoku_single_clue.npz', 'sudoku_single_clue_b2.npz']
        if a.solve:
            targets += ['graded_chains.npz', 'graded_chains_b2.npz', 'swap_partners.npz']
        check(not any((a.out / k).exists() for k in targets), 'Output already exists')
    swaps = {}
    with np.load(COUNTS, allow_pickle=False) as counts:
        for b, data in reconstruct(a.source, a.solve, a.encoding):
            print(
                b,
                'puzzles at levels',
                LEVELS,
                [int((data['steps_reached'] >= k).sum()) for k in LEVELS],
                'reciprocal pairs',
                int(data['swap_valid'].sum() // 2),
                flush=True,
            )
            suffix = '.npz' if b == 'b1' else '_b2.npz'
            if a.single or a.solve:
                write('sudoku_single_clue' + suffix, single(data, b, counts))
            if a.solve:
                write('graded_chains' + suffix, chain(data, b, counts))
                swaps['rows_' + b] = data['rows']
                swaps['partner_' + b] = np.where(data['swap_valid'], data['swap_index'], np.arange(N))
                swaps['reached_L16_' + b] = data['reached_L16']
    if a.solve:
        write('swap_partners.npz', swaps)


if __name__ == '__main__':
    main()
