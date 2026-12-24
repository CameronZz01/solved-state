"""State kept: in how many runs is the old grid returned, and approved, at every one of the 32 updates?

Usage: python3 old_grid_at_every_update.py ARCHIVE_ROOT SOURCES_CSV EXTERNAL_RAW_DIR OUT_CSV
Reads recorded runs only. Run selection is that of first_check_sweep.py.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from first_check_sweep import CAP, EXTERNAL, load

root, sources, external, out = sys.argv[1:]
records = list(csv.DictReader(open(sources, encoding="utf-8-sig")))
puzzles = {r["batch"]: np.load(Path(root, r["puzzle_archive"])) for r in records if r["checkpoint"] == "trm_seed0"}
jobs = [(r["checkpoint"], r["batch"], Path(root, r["input_archive"])) for r in records] + [(c, b, Path(external, f"{c}_{b}.npz")) for c in EXTERNAL for b in ("b1", "b2")]
rows = []
for ck, batch, path in jobs:
    z, p = load(path), puzzles[batch]
    lab_old = p["labels_old"].astype(np.int16)
    oq = z["old_q"][:, :, :CAP] > 0
    at = np.where(oq.any(-1), oq.argmax(-1), -1)
    right = (z["old"][:, :, :CAP] == lab_old[None, :, None]).all(-1)
    s, i = np.nonzero((at >= 0) & np.take_along_axis(right, np.maximum(at, 0)[..., None], 2)[..., 0])
    grid, pos = z["R_H"][s, i].astype(np.int16), z["R_H_q"][s, i] > 0
    assert grid.shape[1] == pos.shape[1] == 32, (ck, batch, grid.shape)
    old = (grid == lab_old[i][:, None]).all(-1)
    rows.append(dict(checkpoint=ck, batch=batch, runs=len(s), old_at_all_32=int(old.all(1).sum()), old_and_approved_at_all_32=int((old & pos).all(1).sum()),
                     updates_with_old=int(old.sum()), updates_with_old_approved=int((old & pos).sum()), updates=int(old.size)))
with open(out, "w", newline="") as h:
    w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
