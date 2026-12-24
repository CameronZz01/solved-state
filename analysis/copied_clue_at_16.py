"""Among wrong grids at update 16 with the state kept: how many are the old solution with only the new clue copied in?

Usage: python3 copied_clue_at_16.py ARCHIVE_ROOT SOURCES_CSV EXTERNAL_RAW_DIR OUT_CSV
Reads recorded runs only. Run selection is that of first_check_sweep.py.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from first_check_sweep import CAP, EXTERNAL, load, rule_valid

root, sources, external, out = sys.argv[1:]
records = list(csv.DictReader(open(sources, encoding="utf-8-sig")))
puzzles = {r["batch"]: np.load(Path(root, r["puzzle_archive"])) for r in records if r["checkpoint"] == "trm_seed0"}
jobs = [(r["checkpoint"], r["batch"], Path(root, r["input_archive"])) for r in records] + [(c, b, Path(external, f"{c}_{b}.npz")) for c in EXTERNAL for b in ("b1", "b2")]
rows = []
for ck, batch, path in jobs:
    z, p = load(path), puzzles[batch]
    lab_old, lab_new, clues = (p[k].astype(np.int16) for k in ("labels_old", "labels_new", "inputs_new"))
    copied = np.where(clues > 1, clues, lab_old)
    oq = z["old_q"][:, :, :CAP] > 0
    at = np.where(oq.any(-1), oq.argmax(-1), -1)
    right = (z["old"][:, :, :CAP] == lab_old[None, :, None]).all(-1)
    s, i = np.nonzero((at >= 0) & np.take_along_axis(right, np.maximum(at, 0)[..., None], 2)[..., 0])
    grid, pos = z["R_H"][:, :, CAP - 1][s, i].astype(np.int16), z["R_H_q"][:, :, CAP - 1][s, i] > 0
    invalid = ~rule_valid(grid)
    copy = invalid & (grid == copied[i]).all(-1)
    rows.append(dict(checkpoint=ck, batch=batch, runs=len(s), invalid=int(invalid.sum()), invalid_approved=int((invalid & pos).sum()), copied_clue=int(copy.sum()), copied_clue_approved=int((copy & pos).sum())))
with open(out, "w", newline="") as h:
    w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
