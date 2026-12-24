"""Recompute Sudoku counts and policy results from run records, without inference."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "analysis" / "data"
NOISE = "released_eqr_noise0.01"
CAP = 16


def count(**masks):
    return {k: int(np.count_nonzero(v)) for k, v in masks.items()}


def cross(out, name, mask, a, b):
    for x in (1, 0):
        for y in (1, 0):
            out[f"{name}_{x}{y}"] = int((mask & (a == x) & (b == y)).sum())


def first(gate):
    pos = gate[:, :CAP]
    return np.where(pos.any(1), pos.argmax(1), CAP - 1)


def unpack(data, name):
    prefix = name + "_"
    q = data[prefix + "q"]
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite scores")
    result = {"q": q, "approve": q > 0}
    for key in data:
        if key.startswith(prefix) and key != prefix + "q":
            result[key[len(prefix):]] = np.unpackbits(data[key], axis=1, bitorder="little").astype(bool)
    return result


def endpoint(x):
    right, yes, valid = (x[k][:, 15] for k in ("right", "approve", "valid"))
    one, steady, three = [x["unchanged"][:, 16-i:16].all(1) for i in (1, 2, 3)]
    verdict = dict(runs=len(right), **count(errors=yes != right, wrong=~right,
        valid_wrong=valid & ~right, valid_wrong_approved=valid & ~right & yes,
        invalid=~valid, invalid_approved=~valid & yes, correct_rejected=right & ~yes))
    invalid = count(invalid=~valid, invalid_approved=~valid & yes, settled=~valid & steady,
        settled_approved=~valid & steady & yes, changing=~valid & ~steady,
        changing_approved=~valid & ~steady & yes)
    cells = {}
    for k, mask in [("wrong_changing", ~right & ~steady), ("wrong_settled", ~right & steady),
                    ("right_changing", right & ~steady), ("right_settled", right & steady)]:
        cells[k], cells[k + "_approved"] = int(mask.sum()), int((mask & yes).sum())
    joint = dict(runs=len(right), **count(right=right, wrong=~right, right_settled=right & steady,
        verdict_is_right=yes == right, verdict_is_valid=yes == valid, verdict_is_settled=yes == steady,
        verdict_is_settled_1=yes == one, verdict_is_settled_3=yes == three, right_is_settled=right == steady))
    joint.update({k: v for k, v in cells.items() if k.startswith("wrong")})
    return verdict, invalid, cells, joint, (right, yes, steady)


def bootstrap(ck, batch, ids, weights, sweep, save):
    """Pair starts by run, average within puzzle and resample whole puzzles."""
    seed = int(hashlib.sha256(f"first-check|{ck}|{batch}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    unique, slot = np.unique(ids, return_inverse=True)
    n = len(unique)
    draws = np.empty((4000, n))
    for i in range(len(draws)):
        draws[i] = np.bincount(rng.integers(0, n, n), minlength=n) / n
    keys, columns = [], []
    for ref in ("fresh_from_1", "fresh_from_m"):
        for m in range(1, CAP + 1):
            a = sweep["retained", m]
            b = sweep["fresh", 1 if ref == "fresh_from_1" else m]
            keys.append((m, ref))
            for left, right, scale in zip(a, b, (100, 1)):
                columns.append(np.bincount(slot, (left.astype(float) - right) * weights * scale))
    values = np.column_stack(columns)
    means = values.mean(0)
    low, high = np.percentile(draws @ values, [2.5, 97.5], axis=0)
    for i, key in enumerate(keys):
        j = 2 * i
        save("first_check_gaps", key, delta_pp=means[j], low95_pp=low[j], high95_pp=high[j],
             updates_delta=means[j+1], updates_low95=low[j+1], updates_high95=high[j+1])


def replay(data, ck, batch, tables, pooled, intervals):
    def save(table, key, **values):
        tables[table][(ck, batch, *key)] = values

    old, warm, full = [unpack(data, key) for key in ("original", "retained", "fresh")]
    yes = old["approve"]
    at = first(yes)
    idx = np.arange(len(at))
    has = yes.any(1)
    ok = has & old["right"][idx, at]
    if not np.array_equal(np.flatnonzero(ok), data["eligible_rows"]):
        raise ValueError(f"Eligibility mismatch for {ck} {batch}")
    fresh = {k: v[ok] for k, v in full.items()}
    pair = dict(original_runs=len(ok), **count(original_no_positive=~has,
        original_wrong_first_positive=has & ~ok, eligible=ok, eligible_at_1_or_2=ok & (at < 2),
        eligible_unchanged_one_at_save=ok & old["unchanged"][idx, at],
        eligible_settled_at_save=ok & (at >= 2) & old["unchanged"][idx, at] & old["unchanged"][idx, at-1]))
    pair.update({f"eligible_h{t+1}": int((ok & (at == t)).sum()) for t in range(CAP)})
    save("first_approval", ("original_fresh",), runs=len(ok), approved=int(has.sum()), wrong=int((has & ~ok).sum()))

    flags = {}
    for name, x, invalid_name in (("old_all", old, "original_scratch"), ("fresh_all", full, "edited_scratch"),
                                  ("warm", warm, "edited_kept"), ("fresh", fresh, None)):
        verdict, invalid, cells, joint, flags[name] = endpoint(x)
        if invalid_name:
            save("invalid_settled", (invalid_name,), **invalid)
        if ck != NOISE:
            save("verdict-check", (name,), **verdict)
            if name in ("warm", "old_all"):
                pooled[ck, "edited" if name == "warm" else "standard"].update(joint)
        if name != "fresh_all":
            pair.update({name + "_" + k: v for k, v in cells.items()})

    ids = idx[ok] % 1200
    rows = np.arange(len(ids))
    weights = 1 / np.bincount(ids)[ids]
    unit = dict(runs=len(ids), puzzles=len(np.unique(ids)))

    def avg(values):
        return float(np.average(values, weights=weights))

    def metrics(right, cost):
        return dict(accuracy_pct=100 * avg(right), mean_updates=avg(cost))

    q, control = warm["q"][:, 0], data["control_q1"]
    same = warm["old"][:, 0] & data["control_old1"]
    traj = dict(**unit, **count(changed_score=q != control, same_decision=(q > 0) == (control > 0),
        both_return_old=same, both_approve_old=same & (q > 0) & (control > 0)))
    if "outputs_differ" in data:
        diff = data["outputs_differ"]
        save("input_reached", (), runs=len(rows), **count(outputs_differ=diff, score_unchanged=q == control,
            score_unchanged_outputs_differ=(q == control) & diff))

    old_grid, yes = warm["old"], warm["approve"]
    stay = old_grid[:, :2].all(1)
    pair["old_at_1_and_2"] = int(stay.sum())
    cross(pair, "old_both_approve_t1_t2", stay, yes[:, 0], yes[:, 1])
    save("same_grid", (), runs=len(rows), **count(old_at_1=old_grid[:, 0], old_at_1_approved=old_grid[:, 0] & yes[:, 0],
        old_at_1_and_2=stay, of_these_approved_at_1=stay & yes[:, 0], of_these_approved_at_2=stay & yes[:, 1],
        old_at_16=old_grid[:, 15], old_at_16_approved=old_grid[:, 15] & yes[:, 15]))
    save("old_grid_at_every_update", (), runs=len(rows), updates=old_grid.size,
        **count(old_at_all_32=old_grid.all(1), old_and_approved_at_all_32=(old_grid & yes).all(1),
                updates_with_old=old_grid, updates_with_old_approved=old_grid & yes))
    invalid = ~warm["valid"][:, 15]
    copied = invalid & warm["copy"][:, 15]
    save("copied_clue_at_16", (), runs=len(rows), **count(invalid=invalid, invalid_approved=invalid & yes[:, 15],
        copied_clue=copied, copied_clue_approved=copied & yes[:, 15]))
    for j in range(CAP):
        bad = ~warm["right"][:, j]
        save("approval_by_update", (j+1,), runs=len(rows), **count(wrong=bad, approved=bad & yes[:, j]))

    race, sweep = [], {}
    for name, start, x in (("warm", "retained", warm), ("fresh", "fresh", fresh)):
        right, yes, match, valid = (x[k] for k in ("right", "approve", "match", "valid"))
        has = yes[:, :CAP].any(1)
        t = first(yes)
        submit = right[rows, t]
        wrong = has & ~submit
        old_answer, copy = x["old"][rows, t], x["copy"][rows, t]
        save("first_approval", ("edited_" + start,), runs=len(rows), **count(approved=has, wrong=wrong,
            wrong_at_1=wrong & (t == 0), old_grid=wrong & old_answer, old_plus_clue=wrong & copy,
            other=wrong & ~old_answer & ~copy))
        end, a, _ = flags[name]
        paired = count(wrong_first_positive=wrong, wrong_at_1_positive=wrong & (t == 0),
            wrong_fallback=~has & ~submit, wrong_submit=~submit, correct_submit=submit,
            wrong_submit_later_right=~submit & end, correct16=end, wrong_approved16=~end & a)
        pair.update({name + "_" + k: v for k, v in paired.items()})
        ever = right.any(1)
        extra = ~submit & ~end & ever
        outcomes = dict(submitted_correct=submit, wrong_right16=~submit & end,
            wrong_wrong16_ever32=extra, never32=~ever, late_only=extra & ~right[:, :16].any(1),
            correct_before_but_not_after_submission=extra & ~(right & (np.arange(32) > t[:, None])).any(1),
            extra_fallback=extra & ~has, extra_before16_submit=extra & (t < 15),
            wrong=~submit, wrong_before16=~submit & (t < 15), correct_wrong16=submit & ~end,
            fallback=~has, fixed16=end, verdict16=a == end)
        traj[name + "_steps"] = avg(t + 1)
        for k, mask in outcomes.items():
            traj[name + "_" + k] = int(mask.sum())
            traj[name + "_" + k + "_pct"] = 100 * avg(mask)
        for m in range(1, CAP+1):
            stop = first(yes[:, :CAP] & (np.arange(CAP) >= m-1))
            sweep[start, m] = right[rows, stop], stop+1
            save("first_check", (start, m), **unit, **metrics(*sweep[start, m]))
        race.append((np.where(has, t, CAP), submit))
        twice = np.zeros_like(yes)
        twice[:, 1:] = yes[:, 1:] & yes[:, :-1]
        for rule, gate in (("first_positive", yes), ("two_positives_in_a_row", twice),
                           ("positive_and_clues_match", yes & match), ("positive_and_rule_valid", yes & valid),
                           ("all_constraints_hold", match & valid)):
            stop = first(gate)
            save("stopping_rules", (start, rule), **metrics(right[rows, stop], stop+1))
    if intervals:
        bootstrap(ck, batch, ids, weights, sweep, save)
    (tw, sw), (tf, sf) = race
    save("stopping_rules", ("both", "race"), **metrics(np.where(tw < tf, sw, sf),
        2 * np.minimum(np.minimum(tw, tf)+1, CAP)))

    if ck != NOISE:
        save("trajectory-check", (), **traj)
        (rw, aw, steady_w), (rf, af, steady_f) = flags["warm"], flags["fresh"]
        w, f = ~rw & aw, ~rf & af
        both = ~rw & ~rf
        cross(pair, "fp16", np.ones_like(w), w, f)
        cross(pair, "both_wrong_approve16", both, aw, af)
        cross(pair, "same_wrong_approve16", both & data["same16"], aw, af)
        pair.update(count(both_wrong=both, both_wrong_kept_fp=w & ~rf, both_wrong_fresh_fp=f & ~rw,
            kept_fp_fresh_correct_approved=w & rf & af, both_approve=aw & af,
            kept_wrong_fresh_right=~rw & rf, fresh_wrong_kept_right=rw & ~rf,
            both_right=rw & rf, both_wrong_settled=both & steady_w & steady_f))
        save("paired_approvals", (), **pair)


def check(name, actual, output):
    keys = {"first_check_gaps": ["m", "reference"], "first_check": ["start", "m"], "stopping_rules": ["start", "rule"],
            "first_approval": ["arm"], "invalid_settled": ["arm"], "verdict-check": ["arm"],
            "approval_by_update": ["update"]}
    cols = ["checkpoint", "setting"] if name == "settled" else ["checkpoint", "batch"] + keys.get(name, [])
    with (DATA / (name + ".csv")).open(newline="", encoding="utf-8-sig") as src:
        expected = [r for r in csv.DictReader(src) if r.get("task", "Sudoku") == "Sudoku" and r["checkpoint"] != "ALL"]
    remaining = dict(actual)
    for row in expected:
        key = tuple(int(row[k]) if k in ("m", "update") else row[k] for k in cols)
        values = remaining.pop(key)
        fields = {k for k, v in row.items() if v and k not in cols + ["panel", "task"]}
        if fields != set(values):
            raise ValueError(f"{name} {key} fields differ: {fields ^ set(values)}")
        for field, value in values.items():
            if not np.isclose(value, float(row[field]), atol=1e-8, rtol=0):
                raise ValueError(f"{name} {key} {field}: computed {value}, expected {row[field]}")
    if remaining:
        raise ValueError(f"{name} has unexpected rows: {list(remaining)}")
    if output:
        fields = list(dict.fromkeys(k for row in actual.values() for k in row))
        with (output / (name + ".csv")).open("x", newline="", encoding="utf-8") as dst:
            writer = csv.DictWriter(dst, cols + fields, lineterminator="\n")
            writer.writeheader()
            for key, values in actual.items():
                writer.writerow(dict(zip(cols, key), **values))
    print(f"{name}: {len(expected)} rows matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write recomputed metrics to a new directory")
    parser.add_argument("--bootstrap", action="store_true", help="Also check paired intervals (4,000 draws per cell)")
    args = parser.parse_args()
    tables, pooled = defaultdict(dict), defaultdict(Counter)
    paths = sorted((HERE / "runs").glob("*.npz"))
    if len(paths) != 42:
        raise ValueError("Expected 40 main and two noise sensitivity records")
    for path in paths:
        ck, batch = path.stem.rsplit("_", 1)
        with np.load(path, allow_pickle=False) as data:
            replay(data, ck, batch, tables, pooled, args.bootstrap)
    tables["settled"] = pooled
    if args.out:
        args.out.mkdir(parents=True)
    for name, actual in tables.items():
        check(name, actual, args.out)
    totals = sum(map(Counter, tables["paired_approvals"].values()), Counter())
    print(f"Main panel: {totals['eligible']} eligible of {totals['original_runs']} original runs")
    print("Wrong approvals at update 16, retained / fresh:",
          totals["warm_wrong_approved16"], "/", totals["fresh_wrong_approved16"])


if __name__ == "__main__":
    main()
