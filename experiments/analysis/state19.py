"""Rebuild the Sudoku state and submission analyses with Python + NumPy.

Run python -B experiments/analysis/state19.py. Inputs have no grids, labels or logits.
* state19_calibration: one row per puzzle. N{scale}_s{seed}_D{depth} is
  whole-grid success. O denotes the earlier default run. _same indicates
  a grid identical to the repeat, irrespective of correctness.
* state19_depth: one row per checkpoint/scale/cohort/puzzle/stream.
  Puzzle IDs follow inference order, rank is the within-cohort permutation
  used for the registered bootstrap. state19_draws supplies seed components.
  "native" denotes the individual ICS settings, including the deterministic
  case. H and H4 denote carry from H and H+4. F starts fresh.
* state19_hrm: one row per puzzle. R, RH, RL carry both, high or low at 16.
  R_H carries both at the original first halt. C denotes unchanged inputs.
  P carries both from the within-cohort partner (-1 means absent).
* Both trajectory files use integer bit masks. Bit t-1 describes update t.
  source_ok and source_q record original correctness and positive score.
  _new, _old, _donor are entire-grid matches to the target, original or
  partner at steps 1..32. _q is score > 0 (halt > continue for HRM).
  _valid is independent satisfaction of all edited givens and all 27 units.
  _q and _valid cover steps 1..16. Verification is replayed from these
  indicators. Raw prediction and grid checks precede anonymization.
* state19_results is regenerated. Accuracy and differences are in percent
  and percentage points, costs in updates, counts in puzzles or streams.
  Puzzle and batch percentile intervals are pointwise and descriptive.
"""

import csv
from itertools import groupby
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "tables").mkdir(exist_ok=True)
DATA = ROOT / "data"
TABLES = ROOT / "tables"


def rows(name):
    with (DATA / f"state19_{name}.csv").open() as f:
        yield from csv.DictReader(f)


def columns(group, skip):
    records = list(group)
    return {k: np.array([r[k] for r in records], dtype=np.int64) for k in list(records[0])[skip:]}


def bits(mask, steps=32):
    return ((mask[:, None] >> np.arange(steps)) & 1).astype(bool)


def first(events):
    # Zero-based submission, with forced submission at the cap.
    return np.where(events.any(1), events.argmax(1), 15)


def metrics(z, arm):
    target = bits(z[arm + "_new"])
    old = bits(z[arm + "_old"])
    valid = bits(z[arm + "_valid"], 16)
    assert np.array_equal(target[:, :16], valid) and not (target & old).any()
    q = first(bits(z[arm + "_q"], 16))
    v = first(valid)
    i = np.arange(len(v))
    return dict(
        q=100 * target[i, q],
        qt=q + 1,
        stale=100 * old[i, q],
        fixed=100 * target[:, 15],
        valid=100 * target[i, v],
        vt=v + 1,
        A16=100 * target[:, :16].mean(1),
        A32=100 * target.mean(1),
        old1=100 * old[:, 0],
        old16=100 * old[:, 15],
        first=100 * target[:, 0],
    )


def interval(a, seed, batch=None, multinomial=False):
    """Paired percentile resampling. Every batch draw reweights by puzzle count."""
    rng = np.random.default_rng(seed)
    if batch is None:
        totals, weights = a, np.ones(len(a))
    else:
        weights = np.bincount(batch, minlength=19).astype(float)
        totals = np.zeros((len(weights), a.shape[1]))
        np.add.at(totals, batch, a)
    n = len(weights)
    sample = []
    for _ in range(20):
        if multinomial:
            w = rng.multinomial(n, np.full(n, 1 / n), size=500)
        else:
            ix = rng.integers(0, n, (500, n)) + n * np.arange(500)[:, None]
            w = np.bincount(ix.ravel(), minlength=500 * n).reshape(500, n)
        w = w.astype(float)
        sample.append((w @ totals) / (w @ weights)[:, None])
    return np.percentile(np.vstack(sample), [2.5, 97.5], axis=0).T


def result(key, n, streams):
    return dict(cohort=key[0], checkpoint=key[1], sigma=key[2], n=n, streams=streams)


def add(out, name, value, ci=(), batch=()):
    out[name] = value
    for suffix, val in zip(("_lo", "_hi", "_batch_lo", "_batch_hi"), [*ci, *batch]):
        out[name + suffix] = val


def calibration():
    z = columns(rows("calibration"), 0)
    assert np.array_equal(z["puzzle"], np.arange(1024))
    out = result(("calibration", "released_EqR", "paired"), 1024, 2048)
    for d in [16, 64]:
        runs = {}
        for tag in ["N0.01", "N0.5", "O"]:
            names = [f"{tag}_s{s}_D{d}" for s in (0, 1)]
            for k in names:
                out[k] = 100 * z[k].mean()
                if tag == "O":
                    out[k + "_same"] = z[k + "_same"].sum()
            runs[tag] = 100 * np.mean([z[k] for k in names], axis=0)
            out[f"{tag}_D{d}"] = runs[tag].mean()
        delta = runs["N0.01"] - runs["N0.5"]
        add(out, f"delta_D{d}", delta.mean(), interval(delta[:, None], 20261218)[0])
    assert 84.4 <= out["N0.01_D16"] <= 88.4
    return out


def depth(key, group, seeds):
    z = columns(group, 3)
    puzzle, stream = z["puzzle"], z["stream"]
    ns = 1 if key[1].startswith("TRM_") else 2
    assert np.array_equal(puzzle + 1200 * stream, np.arange(ns * 1200))
    assert np.array_equal(np.sort(z["rank"][:1200]), np.arange(1200))
    q = bits(z["source_q"], 16)
    old = bits(z["source_ok"])
    h = q.argmax(1)
    mask = q.any(1) & np.take_along_axis(old, h[:, None] + np.arange(5), axis=1).all(1)
    count = np.bincount(puzzle[mask], minlength=1200)
    idx = np.flatnonzero(count)

    def collapse(x):
        return np.bincount(puzzle[mask], weights=x[mask], minlength=1200)[idx] / count[idx]

    out = result(key, len(idx), mask.sum())
    by_arm = {}
    for arm in ("H", "H4", "F"):
        by_arm[arm] = {k: collapse(v) for k, v in metrics(z, arm).items()}
        for name, values in by_arm[arm].items():
            out[arm + "_" + name] = values.mean()
    # Exploratory interaction: use the same puzzle and stream set for every term.
    early, late = by_arm["H"], by_arm["H4"]
    delta = {k: late[k] - early[k] for k in ("q", "fixed", "valid", "qt", "vt", "stale")}
    delta["interaction"] = delta["q"] - delta["fixed"]
    a = np.column_stack(list(delta.values()))
    per = interval(a, 20261219)
    bat = interval(a, 20261219, idx // 64, multinomial=True)
    for k, ci, cb in zip(delta, per, bat):
        add(out, "delta_" + k, delta[k].mean(), ci, cb)
    # The registered time average used a different ordering and seed schedule.
    a32 = (late["A32"] - early["A32"])[:, None]
    order = np.argsort(z["rank"][idx])
    per = interval(a32[order], [20261218, int(seeds["puzzle_seed"])])
    bat = interval(a32, [20261218, int(seeds["batch_seed"])], idx // 64)
    add(out, "delta_A32", a32.mean(), per[0], bat[0])
    return out


def hrm(cohort, group):
    z = columns(group, 1)
    assert np.array_equal(z["puzzle"], np.arange(1200))
    mask = bits(z["source_ok"])[:, 15]
    out = result((cohort, "HRM", "none"), mask.sum(), mask.sum())
    data = {}
    for arm in ["R", "RH", "RL", "F", "R_H"]:
        vals = metrics(z, arm)
        for name, v in vals.items():
            out[arm + "_" + name] = v[mask].mean()
        data[arm] = vals["A16"][mask]
    delta = np.column_stack([data[k] - data["F"] for k in ("R", "RH", "RL")])
    for arm, v, ci in zip(("R", "RH", "RL"), delta.T, interval(delta, 20261218)):
        add(out, arm + "_minus_F_A16", v.mean(), ci)
    for arm in ["RH", "RL"]:
        control = bits(z["C_" + arm + "_old"])[mask]
        for t in (1, 8, 16):
            out[f"C_{arm}_old{t}"] = 100 * control[:, t - 1].mean()
    hi = bits(z["RH_old"])[mask]
    out["RH_left"] = (~hi[:, 0]).sum()
    out["RH_returned"] = (~hi[:, 0] & hi[:, 15]).sum()
    out["R_all_old"] = bits(z["R_old"])[mask].all(1).sum()
    p = z["partner"]
    paired = (p >= 0) & (p != z["puzzle"]) & mask & mask[p]
    assert np.array_equal(p[p[paired]], np.flatnonzero(paired))
    donor = bits(z["P_donor"])[paired]
    out["paired_rows"] = paired.sum()
    out["donor_all"] = donor.all(1).sum()
    out["donor_at16"] = donor[:, 15].sum()
    return out


def compute():
    res = [calibration()]
    for b, group in groupby(rows("hrm"), lambda r: r["cohort"]):
        res.append(hrm(b, group))

    def key(r):
        return r["cohort"], r["checkpoint"], r["sigma"]

    seeds = {key(r): r for r in rows("draws")}
    for k, group in groupby(rows("depth"), key):
        res.append(depth(k, group, seeds.pop(k)))
    assert not seeds and len(res) == 31
    with (TABLES / "state19_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=dict.fromkeys(k for r in res for k in r), lineterminator="\n"
        )
        writer.writeheader()
        for r in res:
            writer.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )
    return res


def tables(records):
    hr = [r for r in records if r["checkpoint"] == "HRM"]
    eq = [r for r in records if r["checkpoint"] == "released_EqR" and r["sigma"] != "paired"]
    eq.sort(key=lambda r: (-float(r["sigma"]), r["cohort"]))
    assert len(hr) == 2 and len(eq) == 4
    assert all(r["R_all_old"] == r["n"] for r in hr)
    assert all(r[k + "_valid"] == r[k + "_fixed"] for r in eq for k in ("H", "H4", "F"))
    assert max(abs(r["delta_interaction"]) for r in records if r["sigma"] == "native") < 1

    def line(fields):
        return " & ".join(map(str, fields)) + r"\\"

    def spread(r, metric):
        return [f"{r[arm + '_' + metric]:.2f}" for arm in ("H", "H4", "F")]

    def ci(r, key):
        return f"[{r[key + '_lo']:.2f}, {r[key + '_hi']:.2f}]"

    def save(name, lines):
        (TABLES / f"state19_{name}.tex").write_text("\n".join(lines) + "\n")

    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}crrrrrrrrrrrr@{}}\toprule",
        r"& & \multicolumn{4}{c}{Mean accuracy, segments 1--16} & \multicolumn{4}{c}{Accuracy at segment 16} & \multicolumn{3}{c}{High only, old grid}\\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(l){11-13}",
        r"C & $n$ & Both & High & Low & Fresh & Both & High & Low & Fresh & At 1 & At 16 & Return\\\midrule",
    ]
    for r in hr:
        vals = [f"{r[arm + '_' + k]:.2f}" for k in ("A16", "fixed") for arm in ("R", "RH", "RL", "F")]
        lines.append(
            line(
                [
                    r["cohort"][-1],
                    r["n"],
                    *vals,
                    f"{r['RH_old1']:.2f}",
                    f"{r['RH_old16']:.2f}",
                    f"{r['RH_returned']}/{r['RH_left']}",
                ]
            )
        )
    save("hrm", [*lines, r"\bottomrule\end{tabular*}"])
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rcrrrrrrrrrrrrr@{}}\toprule",
        r"& & & \multicolumn{3}{c}{$q$ accuracy} & \multicolumn{3}{c}{16 and $V$ accuracy} & \multicolumn{3}{c}{$q$ steps} & \multicolumn{3}{c}{$V$ steps}\\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(l){13-15}",
        r"$\sigma$ & C & $n$ / streams" + 4 * r" & $H$ & $H{+}4$ & F" + r"\\\midrule",
    ]
    for r in eq:
        vals = [v for k in ["q", "fixed", "qt", "vt"] for v in spread(r, k)]
        lines.append(line([r["sigma"], r["cohort"][-1], f"{r['n']} / {r['streams']}", *vals]))
    lines.extend(
        [
            r"\midrule\end{tabular*}\par\nointerlineskip",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rcrrrrrr@{}}",
            r"$\sigma$ & C & $\Delta A_{32}$ [95\% CI] & $\Delta_q$ & $\Delta_{16}$ & $\Delta_V$ & $I$ [95\% CI] & $I$ batch CI\\\midrule",
        ]
    )
    for r in eq:
        vals = [f"${r['delta_' + k]:+.2f}$" for k in ["q", "fixed", "valid"]]
        lines.append(
            line(
                [
                    r["sigma"],
                    r["cohort"][-1],
                    f"${r['delta_A32']:+.2f}$ ${ci(r, 'delta_A32')}$",
                    *vals,
                    f"${r['delta_interaction']:+.2f}$ ${ci(r, 'delta_interaction')}$",
                    f"${ci(r, 'delta_interaction_batch')}$",
                ]
            )
        )
    save("eqr", [*lines, r"\bottomrule\end{tabular*}"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to preserve validation checks.")
    tables(compute())
    print("Rebuilt HRM, calibration and 28 capture comparisons.")
