"""Convert a raw prediction archive into replay events."""

import argparse
from pathlib import Path

import numpy as np


def valid(grid):
    rows = grid.reshape(-1, 9, 9)
    boxes = rows.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    ok = np.ones(len(rows), dtype=bool)
    for units in (rows, rows.transpose(0, 2, 1), boxes):
        ok &= (np.sort(units, axis=-1) == np.arange(2, 11)).all((1, 2))
    return ok.reshape(grid.shape[:2])


def derive(raw, puzzles):
    if not np.array_equal(raw["rows"], puzzles["rows"]):
        raise ValueError("Puzzle order mismatch")
    h = raw["H"].reshape(-1)
    n = len(h)
    slot = np.arange(n) % 1200
    old, new, clues = (puzzles[k][slot] for k in ("labels_old", "labels_new", "inputs_new"))
    copy = np.where(clues > 1, clues, old)
    out = {}

    def score(key):
        q = raw[key + "_q"] if key + "_q" in raw else raw[key + "_qh"] - raw[key + "_qc"]
        return q.reshape(n, -1)

    def grid(key):
        return raw[key].reshape(n, -1, 81)

    def record(name, key, keep, steps):
        g = grid(key)[keep, :steps]
        q = score(key)[keep, :steps]
        if not np.isfinite(q).all():
            raise ValueError(f"Nonfinite scores in {name}")
        target = old if name == "original" else new
        right = (g == target[keep, None]).all(-1)
        flags = dict(right=right, valid=valid(g))
        flags["unchanged"] = np.zeros_like(right)
        flags["unchanged"][:, 1:] = (g[:, 1:] == g[:, :-1]).all(-1)
        if name != "original":
            flags["old"] = (g == old[keep, None]).all(-1)
            flags["copy"] = (g == copy[keep, None]).all(-1)
            given = clues[keep, None]
            flags["match"] = ((given <= 1) | (g == given)).all(-1)
        out[name + "_q"] = q
        for flag, mask in flags.items():
            out[name + "_" + flag] = np.packbits(mask, axis=1, bitorder="little")
        return g[:, 15], right, q

    _, right, q = record("original", "old", slice(None), 16)
    at = (q > 0).argmax(1)
    if not np.array_equal(h, np.where((q > 0).any(1), at + 1, 0)):
        raise ValueError("Saved update differs from first approval")
    keep = (h > 0) & right[np.arange(n), at]
    out["eligible_rows"] = np.flatnonzero(keep).astype("uint16")
    retained, _, _ = record("retained", "R_H", keep, 32)
    fresh, _, _ = record("fresh", "F", slice(None), 32)
    out["same16"] = (retained == fresh[keep]).all(-1)
    out["control_q1"] = score("C_H")[keep, 0]
    out["control_old1"] = (grid("C_H")[keep, 0] == old[keep]).all(-1)
    if "logits1_C_H" in raw:
        diff = raw["logits1_C_H"] != raw["logits1_R_H"]
        out["outputs_differ"] = diff.reshape(n, -1)[keep].any(1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("puzzles", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    with np.load(args.puzzles, allow_pickle=False) as p:
        puzzles = {k: p[k] for k in ("rows", "labels_old", "labels_new", "inputs_new", "inputs_old")}
    if len(set(puzzles["rows"].tolist())) != 1200:
        raise ValueError("Expected 1200 unique puzzles")
    if not ((puzzles["inputs_old"] != puzzles["inputs_new"]).sum(1) == 1).all():
        raise ValueError("Expected one edited clue")
    if not (puzzles["labels_old"] != puzzles["labels_new"]).any(1).all():
        raise ValueError("Unchanged solution")
    with np.load(args.raw, allow_pickle=False) as raw:
        data = derive(raw, puzzles)
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            if set(ref.files) != set(data):
                raise ValueError("Unexpected fields")
            for k, a in data.items():
                np.testing.assert_array_equal(a, ref[k], err_msg=k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **data)
    print(args.output, len(data["eligible_rows"]), "eligible runs")


if __name__ == "__main__":
    main()
