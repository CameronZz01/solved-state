"""Unit-level inputs for retrospective timing comparisons. No inference or writes.

Run python -B experiments/analysis/timing_inputs.py to check the archived points. Each panel
has one row per puzzle, layout or complete reciprocal pair. Eligible streams
within a puzzle/layout, or both directions of a pair, receive equal weight.
Y is the submitted success fraction, C the mean post-edit cost. Column t-1
of hit gives the fraction on the OTHER start first correct at update t.
Missing mass is never correct through T. First hits can occur before m.

Only the reference policy checks the score. It submits at the first q > 0
from m onward, falling back to T. No extra agreement with givens, map repair
or verifier is required to submit. Sudoku (including reverse) uses F at m=1.
Shortenings use R at m=5, both for round-32 and early source capture. Detours
use F at m=1, on eligible blocked layouts without requiring a sham or partner.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "tables").mkdir(exist_ok=True)
DATA = ROOT / "data"
TABLES = ROOT / "tables"


def _rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _panel(kind, model, cohort, unit, mask, correct, positive, other, m=1):
    """Inputs have axes (stream or direction, unit[, update])."""
    assert mask.dtype == bool and mask.ndim == 2 and mask.any()
    assert correct.shape == positive.shape == other.shape
    assert mask.shape == correct.shape[:2] and correct.ndim == 3
    assert correct.dtype == positive.dtype == other.dtype == bool
    T = correct.shape[2]
    assert 1 <= m <= T
    _, group = np.nonzero(mask)
    counts = mask.sum(axis=0)
    used = counts > 0
    trigger = positive[mask]
    trigger[:, : m - 1] = False
    trigger[:, -1] = True
    index = trigger.argmax(1)
    success = correct[mask][np.arange(len(group)), index]
    paths = other[mask]
    hist = np.zeros((len(counts), T), dtype=float)
    np.add.at(hist, (group, paths.argmax(1)), paths.any(1))

    def average(x):
        return np.bincount(group, weights=x, minlength=len(counts))[used] / counts[used]

    return dict(
        id=f"{kind}|{model}|{cohort}",
        kind=kind,
        model=model,
        cohort=cohort,
        T=T,
        unit=unit,
        Y=average(success),
        C=average(index + 1),
        hit=hist[used] / counts[used, None],
    )


def _point(p):
    """Check by spending the observed budget on the cheapest first hits."""
    h = p["hit"].sum(0)
    k = np.arange(1, p["T"] + 1)
    cost = h * k
    remaining = p["C"].sum() - (cost.cumsum() - cost)
    solved = np.minimum(h, np.maximum(0, remaining) / k).sum()
    n = len(p["Y"])
    return np.array([n, 100 * p["Y"].mean(), p["C"].mean(), 100 * solved / n])


def _check(p, ref, fields):
    target = np.array([float(ref[key]) for key in fields])
    np.testing.assert_allclose(_point(p), target, rtol=0, atol=1e-9, err_msg=p["id"])


def _sudoku():
    first = {
        (r["cohort"], r["checkpoint"], r["level"]): r
        for r in _rows(DATA / "givens.csv")
        if r["rule"] == "first"
    }
    with np.load(DATA / "stopping.npz", allow_pickle=False) as z:
        for row in _rows(DATA / "stop_sudoku.csv"):
            b, model, k = row["cohort"], row["model"], row["clues"]
            key = f"{b}|{model}|{k}|"
            mask = z[key + "cold|mask"]
            assert mask.any(0).all() and np.array_equal(mask, z[key + "warm|mask"])
            name = (
                model.replace("ICS_", "ICS-")
                .replace("_seed", " ")
                .replace("released_EqR", "Released EqR")
            )
            q = z[key + "cold|q"]
            assert np.isfinite(q[mask]).all()
            p = _panel(
                "sudo" + k,
                name,
                "C" + b[-1],
                "puzzle",
                mask,
                z[key + "cold|ok"],
                q > 0,
                z[key + "warm|ok"],
            )
            _check(p, row, ("n", "F_stop", "F_cost", "R_upper"))
            r = first[b, name, k]
            np.testing.assert_allclose(
                _point(p)[:3], [float(r[a]) for a in ("n", "F", "F_steps")], rtol=0, atol=1e-9
            )
            np.testing.assert_allclose(
                100 * p["hit"].sum(1).mean(), float(row["R_ever"]), rtol=0, atol=1e-9
            )
            yield p


def _shortenings():
    late = {
        r["weight"]: r
        for r in _rows(DATA / "clock19.csv")
        if (r["edit"], r["policy"], r["competing"]) == ("near_10", "R", "F")
    }
    early = {r["weight"]: r for r in _rows(DATA / "early_capture_results.csv")}
    with np.load(ROOT.parent / "mazes/data/maze19_units.npz", allow_pickle=False) as b, np.load(
        DATA / "early_capture_units.npz", allow_pickle=False
    ) as z:
        ei = b["edits"].tolist().index("near_10")
        feasible = b["feasible"][ei]
        for w in ("W1", "W2"):
            wi = b["weights"].tolist().index(w)
            eligible = feasible & b["source_ok"][wi].all(1)
            partner = b["partner"][wi, ei]
            first = np.flatnonzero(partner > np.arange(len(partner)))
            pair = np.stack([first, partner[first]])
            assert (partner >= 0).sum() == pair.size and eligible[pair].all()
            np.testing.assert_array_equal(partner[pair], pair[::-1])
            fresh = b["board_F"][wi, ei]
            p = _panel(
                "near",
                w,
                "C3",
                "pair",
                np.ones(pair.shape, bool),
                b["board_R"][wi, ei][pair],
                b["positive_R"][wi, ei][pair],
                fresh[pair],
                5,
            )
            _check(p, late[w], ("pairs", "accuracy", "mean_rounds", "bound"))
            yield p

            trigger = z[w + "_old_positive"]
            assert trigger.shape == (len(feasible), 16)
            fired = feasible & trigger.any(1)
            take = fired & z[w + "_old_ok"][np.arange(len(fired)), trigger.argmax(1)]
            p = _panel(
                "early",
                w,
                "C3",
                "layout",
                take[None, :],
                z[w + "_early_hit"][None],
                z[w + "_early_positive"][None],
                fresh[None],
                5,
            )
            row = early[w]
            assert (feasible.sum(), fired.sum(), take.sum(), eligible[take].sum()) == tuple(
                int(row[k]) for k in ("feasible", "triggered", "eligible", "also_late")
            )
            np.testing.assert_allclose(
                _point(p)[1:3], [float(row[k]) for k in ("early", "early_steps")], rtol=0, atol=1e-9
            )
            yield p


def _label(w):
    if w == "hrm0":
        return "HRM"
    if w.startswith("W"):
        return w
    return ("EqR " if w.startswith("eqr") else "TRM ") + w[-1]


def _detours():
    path = DATA / "detour_stopping.csv"
    refs = (
        {r["weight"]: r for r in _rows(path) if r["arm"] == "block" and r["m"] == "1"}
        if path.exists()
        else None
    )
    with np.load(DATA / "detour_units.npz", allow_pickle=False) as z:
        for w in ("trm0", "trm1", "trm2", "eqr0", "eqr1", "eqr2", "W1", "W2"):
            key = w + "__"
            old = (z[key + "old_s"] & 1) != 0
            unique = w.startswith("W")
            eligible = old[..., -3:].all(-1) if unique else old[..., -1]
            mask = eligible & z[key + "block_ok"]
            p = _panel(
                "unique" if unique else "hard",
                _label(w),
                "new",
                "layout",
                mask,
                (z[key + "block_F_s"] & 1) != 0,
                z[key + "block_F_pos"],
                (z[key + "block_R_s"] & 1) != 0,
            )
            assert p["T"] == (32 if unique else 16)
            if refs is not None:
                _check(p, refs[w], ("n", "F", "tF", "R_ceiling_at_tF"))
            yield p


def _reverse():
    # Joint eligibility of one- and sixteen-conflict sources, intact states.
    fixed = {
        (r["cohort"], r["model"], r["metric"]): r
        for r in _rows(DATA / "source19_results.csv")
        if r["test"] == "P1" and r["group"] == "1_16"
    }
    path = DATA / "fixed_target_timing.csv"
    refs = (
        {
            (r["cohort"], r["model"]): r
            for r in _rows(path)
            if r["start"] == "F" and r["contrast"] == "R16"
        }
        if path.exists()
        else None
    )
    with np.load(DATA / "components.npz", allow_pickle=False) as z:
        for w in ("eqr0", "eqr1", "eqr2", "trm0", "trm1", "trm2", "hrm0"):
            for b in ("1", "2"):
                key = f"b{b}_{w}_B_"
                mask = z[key + "mask"]
                fresh = z[key + "b_0_0"]
                f, r = (fresh & 7) == 1, (z[key + "b_16_16"] & 7) == 1
                p = _panel("reverse", _label(w), "C" + b, "puzzle", mask, f, (fresh & 8) != 0, r)
                # HRM is an additional comparison outside the six-model P1 results.
                if w != "hrm0":
                    weights = 1 / mask.sum(0)[np.where(mask)[1]]
                    for metric, path_ok in (("F", f), ("R16", r)):
                        ref = fixed[b, w[:-1] + "_seed" + w[-1], metric]
                        assert len(p["Y"]) == int(ref["n"]) and mask.sum() == int(ref["streams"])
                        y = np.average(path_ok[..., -1][mask], weights=weights)
                        np.testing.assert_allclose(100 * y, float(ref["estimate"]), rtol=0, atol=1e-9)
                if refs is not None:
                    _check(p, refs[b, _label(w)], ("n", "submit", "steps", "other_bound_at_this_cost"))
                yield p


def panels():
    """Yield 52 forward Sudoku, four shortening, eight detour and 14 reverse cells."""
    if not __debug__:
        raise RuntimeError("Run without -O to retain checks.")
    yield from _sudoku()
    yield from _shortenings()
    yield from _detours()
    yield from _reverse()


if __name__ == "__main__":
    rows = list(panels())
    assert len(rows) == len({p["id"] for p in rows}) == 78
    print("panel  unit  n  submission(%)  cost  competing bound(%)")
    for p in rows:
        n, acc, cost, bound = _point(p)
        print(p["id"], p["unit"], int(n), f"{acc:.6f} {cost:.6f} {bound:.6f}")
