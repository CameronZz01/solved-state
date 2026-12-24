"""Rebuild both fixed-target Sudoku tables from anonymous indicators.

Run python -B experiments/analysis/source19.py. In data/source19_units.npz each b1_ or b2_
array uses a common row order (1200 targets in consecutive minibatches of 64).
Rows in original and partner are zero-based positions in this cohort. Block -1
marks targets outside the four-partner design. Valid and rewrites index the
three source levels 1, 4 and 16. Rewrites count changed answers on blank cells,
with -1 for an unavailable variant.

Per checkpoint, the first two axes are target and inference stream. The boolean
good and reverse_good arrays mark solved sources for the forward edit and for
each reverse level. The p0 outcome order is R,F,U0,U1,U2,U3 and the p1 order is
F,R1,R4,R16. Outcomes code 1 for the target, 2 for the source, 0 otherwise.
The two decode_changed flags mark disagreement of full outputs across all
four or only the three added swaps, with no cells disclosed.
Unused positions are padding and must be excluded using the design and masks.
"""

from pathlib import Path
from hashlib import sha256
import csv

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "tables").mkdir(exist_ok=True)
MODELS = tuple(f"{f}_seed{i}" for f in ("trm", "eqr") for i in range(3))
LEVELS = (1, 4, 16)
DID = "eqr2_minus_trm2"
REPS = 10_000


def p0_mask(d, m):
    good = d[m + "_good"]
    return good & good[d["partner"]].all(1) & (d["block"] >= 0)[:, None]


def check_design(d, c):
    idx = np.arange(1200)
    orig, partners, block = d["original"], d["partner"], d["block"]
    keep = block >= 0
    valid = d["valid"]
    assert valid.shape == (1200, 3) and (valid[:, 1:] <= valid[:, :-1]).all()
    assert tuple(valid.sum(0)) == ((1200, 889, 495) if c == 1 else (1200, 897, 492))
    assert np.array_equal(d["rewrites"] >= 0, valid)
    assert np.array_equal(orig[orig], idx)
    assert (orig >= 0).all() and (partners >= 0).all()
    assert (partners[~keep] == idx[~keep, None]).all()
    assert np.array_equal(orig[keep], partners[keep, 0])
    assert (np.diff(np.sort(partners[keep], axis=1), axis=1) > 0).all()
    pair = orig != idx
    trm, eqr = d["trm_seed2_good"], d["eqr_seed2_good"]
    flows = eqr & eqr[orig]
    joint = pair & (trm & trm[orig])[:, 0] & flows.any(1)
    assert (joint | ~keep).all()
    assert np.array_equal(p0_mask(d, "trm_seed2")[:, 0], keep)
    assert np.array_equal(p0_mask(d, "eqr_seed2"), flows & keep[:, None])
    for p in partners.T:
        assert np.array_equal(p[p], idx) and (p[keep] != idx[keep]).all()
        assert np.array_equal(block[p], block)
        assert np.array_equal(idx[p] // 64, idx // 64)
        assert np.array_equal(valid[p, 2], valid[:, 2])
        assert np.array_equal(flows[p], flows)
    sizes = np.bincount(block[keep])
    assert np.isin(sizes, [8, 10, 12, 14]).all()
    counts = pair.sum() // 2, joint.sum() // 2, keep.sum() // 2, len(sizes)
    assert counts == ((587, 399, 343, 70) if c == 1 else (592, 409, 327, 67))
    for m in MODELS:
        shape = 1200, 2 if m.startswith("eqr") else 1
        assert d[m + "_good"].shape == shape
        reverse = d[m + "_reverse_good"]
        assert reverse.shape == shape + (3,) and (valid[:, None] | ~reverse).all()
        for arm, length, fresh in (("_p0", 6, 1), ("_p1", 4, 0)):
            code = d[m + arm]
            assert code.shape == shape + (length,)
            assert np.isin(code, [0, 1, 2]).all() and (code[..., fresh] < 2).all()
    return flows & keep[:, None]


def puzzle_means(mask, values):
    """Normalize streams separately within each target, retaining original row order."""
    rows = np.flatnonzero(mask.any(1))
    w = mask[rows] / mask[rows].sum(1, keepdims=True)
    stats = {k: (x[rows] * w).sum(1) for k, x in values.items()}
    return rows, w, stats


def independent(p):
    return 1 - np.prod(p, axis=-1) - np.prod(1 - p, axis=-1)


def aggregate(units, x, nstreams):
    """Evaluate all outcomes under the same multiplicities, including plug-in references."""
    cluster_totals = units @ x
    # The last columns contain each stream's mass and marginal contributions.
    k = x.shape[1] - 1 - nstreams * 4
    values = cluster_totals[..., :k] / cluster_totals[..., k, None]
    if not nstreams:
        return values
    extra = cluster_totals[..., k + 1 :].reshape(*values.shape[:-1], nstreams, 4)
    mass, wins = extra[..., :1], extra[..., 1:]
    p = wins.sum(axis=-2) / mass.sum(axis=-2)
    pooled = independent(p)
    by_flow = independent(np.divide(wins, mass, out=np.zeros_like(wins), where=mass > 0))
    weighted = (by_flow * mass[..., 0]).sum(axis=-1) / mass[..., 0].sum(axis=-1)
    return np.concatenate([values, pooled[..., None], weighted[..., None]], axis=-1)


def resample(name, labels, x, streams):
    """Sample complete units with replacement. The denominator is the resulting target count."""
    _, idx = np.unique(labels, return_inverse=True)
    groups = int(idx.max()) + 1
    totals = np.zeros((groups, x.shape[1]))
    np.add.at(totals, idx, x)
    key = int(sha256(name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([20261219, key])
    draws = []
    for start in range(0, REPS, 500):
        count = min(500, REPS - start)
        chosen = rng.integers(groups, size=(count, groups))
        flat = chosen + groups * np.arange(count)[:, None]
        multiplicity = np.bincount(flat.ravel(), minlength=groups * count).reshape(count, groups)
        draws.append(aggregate(multiplicity, totals, streams))
    return np.percentile(np.vstack(draws) * 100, [2.5, 97.5], axis=0)


def summarize(c, test, model, group, rows, streams, units, stats, extras=None):
    names = list(stats)
    x = np.column_stack([*stats.values(), np.ones(len(rows))])
    nstreams = 0
    if extras is not None:
        names.extend(["independent", "by_stream"])
        nstreams = extras.shape[1]
        x = np.column_stack([x, extras.reshape(len(rows), -1)])
    # Stream and partner averages share a denominator of six.
    assert np.allclose(6 * x, np.rint(6 * x))
    x = np.rint(6 * x)
    # Both designated checkpoints and their difference use identical draws.
    shared = test == "P0" and (model == DID or model.endswith("seed2"))
    prefix = f"b{c}/P0/DiD" if shared else f"b{c}_{model}/{test}"
    if test == "P1":
        prefix += "/" + group
    mean = aggregate(np.ones(len(rows)), x, nstreams) * 100
    ci = resample(prefix + "/ci", units, x, nstreams)
    batch = resample(prefix + "/batch_ci", rows // 64, x, nstreams)
    for j, metric in enumerate(names):
        primary = metric == "DID_Unew-R" or (
            model.endswith("seed2") and group == "1_16" and metric == "R16-R1"
        )
        yield dict(
            cohort=c,
            test=test,
            model=model,
            group=group,
            metric=metric,
            primary=int(primary),
            n=len(rows),
            streams=streams,
            blocks=len(np.unique(units)) if test == "P0" else "",
            estimate=mean[j],
            lo=ci[0, j],
            hi=ci[1, j],
            batch_lo=batch[0, j],
            batch_hi=batch[1, j],
        )


def swaps(c, d):
    main = {}
    for m in MODELS:
        good = p0_mask(d, m)
        y = d[m + "_p0"]
        arms = ["R", "F", "U0", "U1", "U2", "U3"]
        acc = {name: (y[..., j] == 1).astype(float) for j, name in enumerate(arms)}
        new = y[..., 3:] == 1
        count = new.sum(-1)
        acc["Unew"] = count / 3
        values = dict(acc)
        values["R-F"] = acc["R"] - acc["F"]
        for arm in ["U0", "U1", "U2", "U3", "Unew"]:
            for base in ("R", "F", "U0"):
                if arm != base:
                    values[arm + "-" + base] = acc[arm] - acc[base]
        values["mixed"] = (count > 0) & (count < 3)
        values["mixed4"] = (count + acc["U0"] > 0) & (count + acc["U0"] < 4)
        for j, name in enumerate(("all4", "new3")):
            values[name + "_decode"] = d[m + "_decode_changed"][..., j]
            changed = values["mixed4" if j == 0 else "mixed"]
            assert (values[name + "_decode"] | ~changed).all()
            values[name + "_any_flow"] = (good & changed).any(1, keepdims=True)
        values["Unew_source"] = (y[..., 3:] == 2).mean(-1)
        values["Unew_other"] = (y[..., 3:] == 0).mean(-1)
        for j, arm in enumerate(arms):
            if arm != "F":
                values[arm + "_source"] = y[..., j] == 2
                values[arm + "_other"] = y[..., j] == 0
        rows, weights, stats = puzzle_means(good, values)
        assert (stats["mixed"] <= stats["mixed4"]).all()
        # Marginal rates carry the same within-target weights as observed mixing.
        aux = np.concatenate([weights[..., None], weights[..., None] * new[rows]], axis=2)
        yield from summarize(c, "P0", m, "all", rows, int(good.sum()), d["block"][rows], stats, aux)
        if m.endswith("seed2"):
            main[m] = rows, stats
    rows, e = main["eqr_seed2"]
    rows_t, t = main["trm_seed2"]
    assert np.array_equal(rows, rows_t)
    did = {}
    for arm in ["R", "F", "U0", "U1", "U2", "U3", "Unew"]:
        did["eqr_" + arm], did["trm_" + arm] = e[arm], t[arm]
        if arm.startswith("U"):
            for base in ("R", "F", "U0"):
                if base != arm:
                    contrast = arm + "-" + base
                    did["DID_" + contrast] = e[contrast] - t[contrast]
    yield from summarize(c, "P0", DID, "all", rows, "", d["block"][rows], did)


def reverse_edits(c, d):
    for m in MODELS:
        y = d[m + "_p1"]
        for ids in ((0, 2), (0, 1, 2), (0, 1), (1, 2)):
            group = "_".join(str(LEVELS[i]) for i in ids)
            good = d[m + "_reverse_good"][..., ids].all(-1) & d["valid"][:, ids].all(1)[:, None]
            values = {"F": (y[..., 0] == 1).astype(float)}
            for j in ids:
                arm = f"R{LEVELS[j]}"
                z = y[..., j + 1]
                values[arm] = (z == 1).astype(float)
                values[arm + "_source"] = z == 2
                values[arm + "_other"] = z == 0
                values[arm + "-F"] = values[arm] - values["F"]
                for i in ids:
                    if i < j:
                        base = f"R{LEVELS[i]}"
                        diff = values[arm] - values[base]
                        assert np.array_equal(diff, values[arm + "-F"] - values[base + "-F"])
                        values[arm + "-" + base] = diff
                        for kind in ("_source", "_other"):
                            a, b = arm + kind, base + kind
                            values[a + "-" + b] = values[a].astype(float) - values[b]
            rows, _, stats = puzzle_means(good, values)
            yield from summarize(c, "P1", m, group, rows, int(good.sum()), rows, stats)


def calculate():
    entries = []
    with np.load(ROOT / "data/source19_units.npz", allow_pickle=False) as z:
        for c in (1, 2):
            prefix = f"b{c}_"
            d = {k[len(prefix) :]: z[k] for k in z if k.startswith(prefix)}
            check_design(d, c)
            entries.extend(swaps(c, d))
            entries.extend(reverse_edits(c, d))
    assert sum(r["primary"] for r in entries) == 6
    return entries


def write_tables(entries):
    by_key = {(r["cohort"], r["model"], r["group"], r["metric"]): r for r in entries}
    assert len(by_key) == len(entries)

    def interval(r):
        return r"\({estimate:.2f}\,[{lo:.2f},{hi:.2f}]\)".format(**r)

    start = [r"\begingroup\footnotesize\setlength{\tabcolsep}{1.4pt}\renewcommand{\arraystretch}{1.02}"]
    first = start + [
        r"\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcrrrrrrrrrrr@{}}\toprule",
        r"ICS & C & $n$ & R & F & $U_0$ & $U_1$ & $U_2$ & $U_3$ & $\bar U$ & Mix & Ind. & $\bar U-R$ [95\% CI]\\\midrule",
    ]
    second = start + [
        r"\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcrrrrrrrrrr@{}}\toprule",
        r"& & \multicolumn{5}{c}{Solved both sources (1 and 16)} & \multicolumn{5}{c}{Solved all three sources}\\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        r"ICS & C & $n$ & $R_1$ & $R_{16}$ & F & $R_{16}-R_1$ [95\% CI] & $n$ & $R_1$ & $R_4$ & $R_{16}$ & F\\\midrule",
    ]
    for m in MODELS:
        if m == "eqr_seed0":
            first.append(r"\addlinespace[2pt]")
            second.append(r"\addlinespace[2pt]")
        for c in (1, 2):

            def row(group, metric):
                return by_key[c, m, group, metric]

            def cells(group, *keys):
                return [str(row(group, "F")["n"])] + [f"{row(group, k)['estimate']:.2f}" for k in keys]

            family = "TRM" if m.startswith("trm") else "EqR"
            label = [family + " " + m[-1] if c == 1 else "", str(c)]
            swaps = cells("all", "R", "F", "U0", "U1", "U2", "U3", "Unew", "mixed", "independent")
            first.append(" & ".join(label + swaps + [interval(row("all", "Unew-R"))]) + r"\\")
            pair = cells("1_16", "R1", "R16", "F") + [interval(row("1_16", "R16-R1"))]
            common = cells("1_4_16", "R1", "R4", "R16", "F")
            second.append(" & ".join(label + pair + common) + r"\\")
    first.append(r"\midrule")
    for c in (1, 2):
        result = by_key[c, DID, "all", "DID_Unew-R"]
        first.append(
            r"\multicolumn{12}{@{}l}{Cohort "
            + str(c)
            + r", difference in $\bar U-R$ (EqR 2 minus TRM 2)} & "
            + interval(result)
            + r"\\"
        )
    for name, lines in (("p0", first), ("p1", second)):
        lines.append(r"\bottomrule\end{tabular*}\endgroup")
        (ROOT / f"tables/source19{name}.tex").write_text("\n".join(lines) + "\n")


def main():
    if not __debug__:
        raise RuntimeError("Run without Python -O to retain checks")
    entries = calculate()
    write_tables(entries)
    with (ROOT / "tables/source19_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    for r in entries:
        if r["primary"]:
            print("{cohort} {test} {model} {metric}: {estimate:.2f} [{lo:.2f}, {hi:.2f}]".format(**r))


if __name__ == "__main__":
    main()
