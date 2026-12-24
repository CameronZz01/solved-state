"""Compare every field of both maze summaries to the recorded study outputs."""

import csv
from pathlib import Path

import numpy as np

import hard
import trees

ROOT = Path(__file__).resolve().parent


def check(name, rows, keys, count):
    with (ROOT.parent / "analysis" / "data" / name).open(newline="") as stream:
        expected = list(csv.DictReader(stream))

    def key(r):
        return tuple(str(r[k]) for k in keys)

    lookup = {key(r): r for r in expected}
    assert len(expected) == len(lookup) == count
    for row in rows:
        ref = lookup.pop(key(row))
        assert row.keys() == {k for k, v in ref.items() if v != ""}, key(row)
        for field, value in row.items():
            if field not in keys:
                assert abs(value - float(ref[field])) < 1e-8, (key(row), field, value, ref[field])
    assert not lookup
    print(f"{name}: {count} rows matched.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable validation.")
    with np.load(ROOT / "data/hard.npz", allow_pickle=False) as z:
        runs = dict(z)
    hard.check_routes(runs)
    check("maze_hard.csv", hard.summaries(runs), ("checkpoint", "wall", "m"), 192)
    with np.load(ROOT / "data/maze19_units.npz", allow_pickle=False) as z:
        data = dict(z)
    trees.check_tasks(data)
    check("maze19_summary.csv", trees.summaries(data), ("weight", "edit", "unit", "m"), 72)


if __name__ == "__main__":
    main()
