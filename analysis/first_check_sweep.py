"""Replay the stored Sudoku runs under different first checks and stopping rules.

Post hoc analysis. It reads archived answers and scores only; no model is run.

Usage:
    python3 first_check_sweep.py ARCHIVE_ROOT SOURCES_CSV EXTERNAL_RAW_DIR OUT_DIR

Writes the snapshots that build_tables_and_figures.py turns into tables and figures:
    first_check.csv         accuracy and mean updates when the score is ignored before update m
    first_check_gaps.csv    retained minus fresh, with paired puzzle-bootstrap intervals
    first_approval.csv      how often the first approval is wrong, and which wrong grid it approves
    approval_by_update.csv  wrong grids and approved wrong grids at each update (retained start)
    stopping_rules.csv      other stopping rules on the same runs, and a race between the two starts
    same_grid.csv           verdicts on the old grid at update 1, when it stays for update 2, and at update 16
    input_reached.csv       whether the edited clue changed the cell outputs at update 1 (first 14 checkpoints)
"""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

CAP = 16
BOOT = 4000
EXTERNAL = ("GAR", "gaoxin", "jgalego", "eqr2077", "eqr2177", "eqr2277")
UNITS = np.array(
    [[9 * r + c for c in range(9)] for r in range(9)]
    + [[9 * r + c for r in range(9)] for c in range(9)]
    + [[9 * (a + i) + b + j for i in range(3) for j in range(3)] for a in (0, 3, 6) for b in (0, 3, 6)]
)


def rule_valid(grid):
    """Digits are stored as 2..10; a grid is rule-valid if every row, column and box holds all nine."""
    return (np.sort(grid[..., UNITS], -1) == np.arange(2, 11)).all((-1, -2))


def load(path):
    f = np.load(path)
    hrm = "old_qh" in f.files  # HRM stores one stream and separate stop / continue values
    lift = (lambda x: x[None]) if hrm else (lambda x: x)
    out = {"rows": f["rows"], "H": lift(f["H"])}
    for key in ("old", "R_H", "F"):
        out[key] = lift(f[key])
        out[key + "_q"] = lift(f[key + "_qh"] - f[key + "_qc"]) if hrm else f[key + "_q"]
    if "logits1_C_H" in f.files:  # step-1 cell outputs with and without the edit
        out["edited1"], out["control1"] = lift(f["logits1_R_H"]), lift(f["logits1_C_H"])
        out["control_q1"] = (lift(f["C_H_qh"] - f["C_H_qc"]) if hrm else f["C_H_q"])[:, :, 0]
    return out


def first(flag):
    """Index of the first True within the cap, or the last allowed update if there is none."""
    return np.where(flag.any(1), flag.argmax(1), CAP - 1)


def main(root, sources, external, out):
    records = list(csv.DictReader(open(sources, encoding="utf-8-sig")))
    puzzles = {r["batch"]: np.load(Path(root, r["puzzle_archive"])) for r in records if r["checkpoint"] == "trm_seed0"}
    jobs = [("initial", r["checkpoint"], r["batch"], Path(root, r["input_archive"])) for r in records]
    jobs += [("external", c, b, Path(external, f"{c}_{b}.npz")) for c in EXTERNAL for b in ("b1", "b2")]
    sweep, gaps, approvals, by_update, rules, same, reached = [], [], [], [], [], [], []

    for panel, ck, batch, path in jobs:
        z, p = load(path), puzzles[batch]
        assert (z["rows"] == p["rows"]).all(), (ck, batch)
        lab_old, lab_new, clues = (p[k].astype(np.int16) for k in ("labels_old", "labels_new", "inputs_new"))
        given = clues > 1
        copied = np.where(given, clues, lab_old)  # the old solution with only the new clue written in
        unit = dict(panel=panel, checkpoint=ck, batch=batch)

        # Eligible runs: the first positive score on the original puzzle approves the right grid.
        oq = z["old_q"][:, :, :CAP] > 0
        old_right = (z["old"][:, :, :CAP] == lab_old[None, :, None]).all(-1)
        at = np.where(oq.any(-1), oq.argmax(-1), -1)
        ok = (at >= 0) & np.take_along_axis(old_right, np.maximum(at, 0)[..., None], 2)[..., 0]
        s, i = np.nonzero(ok)
        assert (z["H"][s, i] == at[s, i] + 1).all(), (ck, batch)
        w = 1.0 / np.bincount(i, minlength=len(lab_old))[i]
        ids = np.unique(i)
        r = np.arange(len(s))

        # First approvals on the original puzzles, every run from scratch.
        flat_q, flat_right = oq.reshape(-1, CAP), old_right.reshape(-1, CAP)
        t = first(flat_q)
        approved = flat_q.any(1)
        approvals.append(dict(unit, arm="original_fresh", runs=len(t), approved=int(approved.sum()),
                              wrong=int((approved & ~flat_right[np.arange(len(t)), t]).sum()), wrong_at_1="", old_grid="", old_plus_clue="", other=""))

        acc, cost, stop = {}, {}, {}
        for start, key in (("retained", "R_H"), ("fresh", "F")):
            grid = z[key][:, :, :CAP][s, i].astype(np.int16)
            pos = z[key + "_q"][:, :, :CAP][s, i] > 0
            right = (grid == lab_new[i][:, None]).all(-1)
            for m in range(1, CAP + 1):
                gate = pos.copy()
                gate[:, : m - 1] = False
                t = first(gate)
                acc[start, m], cost[start, m] = right[r, t].astype(float), t + 1.0
                sweep.append(dict(unit, start=start, m=m, runs=len(s), puzzles=len(ids),
                                  accuracy_pct=f"{100 * (acc[start, m] * w).sum() / w.sum():.8f}",
                                  mean_updates=f"{(cost[start, m] * w).sum() / w.sum():.8f}"))

            t = first(pos)
            approved = pos.any(1)
            stop[start] = (np.where(approved, t, CAP), right[r, t])
            wrong = approved & ~right[r, t]
            is_old = (grid[r, t] == lab_old[i]).all(-1)
            is_copy = (grid[r, t] == copied[i]).all(-1) & ~is_old
            approvals.append(dict(unit, arm="edited_" + start, runs=len(s), approved=int(approved.sum()), wrong=int(wrong.sum()),
                                  wrong_at_1=int((wrong & (t == 0)).sum()), old_grid=int((wrong & is_old).sum()),
                                  old_plus_clue=int((wrong & is_copy).sum()), other=int((wrong & ~is_old & ~is_copy).sum())))

            valid = rule_valid(grid)
            match = ((grid == clues[i][:, None]) | ~given[i][:, None]).all(-1)
            twice = np.zeros_like(pos)
            twice[:, 1:] = pos[:, 1:] & pos[:, :-1]
            for name, gate in (("first_positive", pos), ("two_positives_in_a_row", twice), ("positive_and_clues_match", pos & match),
                               ("positive_and_rule_valid", pos & valid), ("all_constraints_hold", match & valid)):
                t = first(gate)
                rules.append(dict(unit, start=start, rule=name, accuracy_pct=f"{100 * (right[r, t] * w).sum() / w.sum():.8f}",
                                  mean_updates=f"{((t + 1.0) * w).sum() / w.sum():.8f}"))
            if start == "retained":
                for k in range(CAP):
                    bad = ~right[:, k]
                    by_update.append(dict(unit, update=k + 1, runs=len(s), wrong=int(bad.sum()), approved=int((bad & pos[:, k]).sum())))
                old_grid = (grid == lab_old[i][:, None]).all(-1)
                stay = old_grid[:, 0] & old_grid[:, 1]
                same.append(dict(unit, runs=len(s), old_at_1=int(old_grid[:, 0].sum()), old_at_1_approved=int((old_grid[:, 0] & pos[:, 0]).sum()),
                                 old_at_1_and_2=int(stay.sum()), of_these_approved_at_1=int((stay & pos[:, 0]).sum()), of_these_approved_at_2=int((stay & pos[:, 1]).sum()),
                                 old_at_16=int(old_grid[:, -1].sum()), old_at_16_approved=int((old_grid[:, -1] & pos[:, -1]).sum())))

        # A race: both starts run side by side and the first positive score wins; ties go to the fresh start.
        (tr, rr), (tf, rf) = stop["retained"], stop["fresh"]
        old_wins = tr < tf
        rules.append(dict(unit, start="both", rule="race", accuracy_pct=f"{100 * (np.where(old_wins, rr, rf) * w).sum() / w.sum():.8f}",
                          mean_updates=f"{(2.0 * np.minimum(np.minimum(tr, tf) + 1, CAP) * w).sum() / w.sum():.8f}"))
        if "edited1" in z:
            a, b = (z[k][s, i].reshape(len(s), -1) for k in ("edited1", "control1"))
            differ, flat = (a != b).any(1), z["R_H_q"][:, :, 0][s, i] == z["control_q1"][s, i]
            reached.append(dict(unit, runs=len(s), outputs_differ=int(differ.sum()), score_unchanged=int(flat.sum()), score_unchanged_outputs_differ=int((flat & differ).sum())))

        # Paired puzzle bootstrap: average runs within a puzzle, resample puzzles.
        seed = int(hashlib.sha256(f"first-check|{ck}|{batch}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        draw = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(BOOT)]) / len(ids)
        slot = np.searchsorted(ids, i)
        per = lambda x: np.bincount(slot, x * w, minlength=len(ids))
        for reference in ("fresh_from_1", "fresh_from_m"):
            for m in range(1, CAP + 1):
                ref = ("fresh", 1 if reference == "fresh_from_1" else m)
                d, c = per(acc["retained", m] - acc[ref]), per(cost["retained", m] - cost[ref])
                lo, hi = np.percentile(100 * draw @ d, [2.5, 97.5])
                clo, chi = np.percentile(draw @ c, [2.5, 97.5])
                gaps.append(dict(unit, m=m, reference=reference, delta_pp=f"{100 * d.mean():.8f}", low95_pp=f"{lo:.8f}", high95_pp=f"{hi:.8f}",
                                 updates_delta=f"{c.mean():.8f}", updates_low95=f"{clo:.8f}", updates_high95=f"{chi:.8f}"))
        print(ck, batch, len(s), "runs done", flush=True)

    for name, rows in (("first_check", sweep), ("first_check_gaps", gaps), ("first_approval", approvals),
                       ("approval_by_update", by_update), ("stopping_rules", rules), ("same_grid", same), ("input_reached", reached)):
        with open(Path(out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:5])
