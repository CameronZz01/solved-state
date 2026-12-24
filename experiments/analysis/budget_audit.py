"""Retrospective inference for budget-matched timing bounds. No model calls.
Run from the root with python -B experiments/analysis/budget_audit.py.
"""

from pathlib import Path
import csv, hashlib
import numpy as np
from timing_inputs import panels, _point

ROOT = Path(__file__).resolve().parents[1]
REPS = 10000
ALPHA = 0.05


def coordinates(p):
    y, c, h, T = p["Y"], p["C"], p["hit"], p["T"]
    m = 5 if p["kind"] in ("near", "early") else 1
    assert h.shape == (len(y), T) and c.shape == y.shape
    assert np.all((0 <= y) & (y <= 1)) and np.all((m <= c) & (c <= T))
    assert h.min() >= 0 and h.sum(1).max() <= 1
    k = np.arange(1, T + 1)
    # Each hit is a distribution WITHIN unit, not an average hit time.
    z = y[:, None] - (c[:, None] + h @ np.maximum(k[None, :] - k[:, None], 0)) / k[None, :]
    z = np.column_stack((z, y - h.sum(1)))
    lower = np.r_[-1 - (T - 1) / k, -1.0]
    upper = np.r_[1 - m / k, 1.0]
    assert np.all((z >= lower - 1e-12) & (z <= upper + 1e-12))
    return z, upper - lower


def first(a):
    # Candidate T+1 is the ever-correct ceiling. Prefer smallest k on ties.
    return (a >= a.max(axis=-1, keepdims=True) - 1e-12).argmax(-1)


def eb(v, sd, width, n, count):
    x = np.log(2 * count / ALPHA)
    return v - sd * np.sqrt(2 * x / n) - 7 * width * x / (3 * (n - 1))


def bootstrap(p, z, mu, width):
    """Joint resampling of recorded policy, realized cost and other start."""
    n, T = len(z), p["T"]
    k = np.arange(1, T + 1)
    seed = int(hashlib.sha256(("paired-20261219/" + p["id"]).encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    a = np.column_stack([p["Y"], p["C"], p["hit"]])
    values = []
    # Compress identical units, which is exactly equivalent to resampling their rows.
    uniq, freq = np.unique(a, axis=0, return_counts=True)
    for _ in range(REPS // 250):
        draws = rng.multinomial(n, freq / freq.sum(), size=250)
        totals = draws @ uniq
        hits = totals[:, 2:]
        successes = hits.cumsum(axis=1)
        time = (hits * k).cumsum(axis=1)
        ceilings = np.c_[(totals[:, 1:2] + successes * k - time) / k, successes[:, -1]]
        gaps = (totals[:, :1] - ceilings) / n
        # Each resample must reproduce fractional first-hit packing including ties.
        remaining = totals[:, 1:2] - time + hits * k
        bought = (np.maximum(0, np.minimum(hits, remaining / k))).sum(1)
        assert np.allclose(ceilings.min(1), bought, rtol=0, atol=1e-9)
        values.append(gaps)
    b = np.vstack(values)
    v = b.max(1)
    q = np.quantile(((b - mu) / width).max(1), 1 - ALPHA, method="higher")
    return dict(
        pct025=np.percentile(v, 2.5),
        pct975=np.percentile(v, 97.5),
        boot_lower=np.max(mu - q * width),
        same_k=100 * np.mean(first(b) == first(mu)),
    )


def audit(p, family):
    z, width = coordinates(p)
    n = len(z)
    mu = z.mean(0)
    sd = z.std(0, ddof=1)
    point = mu.max()
    opt = int(first(mu))
    *_, upper = _point(p)
    assert np.isclose(100 * (p["Y"].mean() - point), upper, atol=1e-9, rtol=0)
    loo = ((mu * n - z) / (n - 1)).max(1)
    boot = bootstrap(p, z, mu, width)
    local = eb(mu, sd, width, n, len(mu))
    all_l = eb(mu, sd, width, n, family)
    assert all_l.max() <= local.max() <= point + 1e-12
    label = lambda k: "cover" if k == p["T"] else str(k + 1)
    row = {k: p[k] for k in ["id", "kind", "model", "cohort", "unit", "T"]}
    row.update(
        n=n,
        mean_cost=p["C"].mean(),
        acc=100 * p["Y"].mean(),
        upper=upper,
        coverage=100 * p["hit"].sum(1).mean(),
        gap=100 * point,
        k=label(opt),
        same_k=boot.pop("same_k"),
        loo_min=100 * loo.min(),
        loo_max=100 * loo.max(),
        panel_EB=100 * local.max(),
        all_EB=100 * all_l.max(),
        all_EB_k=label(int(first(all_l))),
        **{k: 100 * v for k, v in boot.items()},
    )
    return row, mu, opt


def test():
    # Ties, no correct hit, fractional last hit, and repeated streams.
    h = np.array([[0, 1, 0], [0, 0.5, 0.5], [0, 0, 0], [1, 0, 0]], float)
    p = dict(hit=h, T=3, Y=np.array([1, 0.5, 1, 0]), C=np.array([1, 1, 1, 1]), kind="test")
    z, w = coordinates(p)
    assert np.isclose(z.mean(0).max(), 0.625 - 0.625)
    assert np.isclose(_point(p)[-1], 62.5)
    assert first(np.array([1, 0, 1])) == 0
    for C, ans in [(3.0, 75.0), (1.25, 100 * (1 + 1.5 + 1 / 3) / 4)]:
        p["C"] = np.full(4, C)
        z, _ = coordinates(p)
        assert np.isclose(100 * (p["Y"].mean() - z.mean(0).max()), ans)
    p["hit"] = h * 0
    assert np.isclose(coordinates(p)[0].mean(0).max(), p["Y"].mean())


def tex(rows):
    names = {
        "sudo1": "One substitution",
        "sudo16": "Sixteen substitutions",
        "near": "Shorten, late source",
        "early": "Shorten, early source",
        "hard": "Block, Hard",
        "unique": "Block, Unique",
        "reverse": "Fixed target",
    }
    order = ["near", "early", "hard", "unique", "reverse", "sudo1", "sudo16"]

    def export(which, file):
        items = [r for key in which for r in rows if r["kind"] == key]
        body = [
            r"\begingroup\footnotesize\setlength{\tabcolsep}{1pt}\renewcommand{\arraystretch}{1.03}",
            r"\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrr@{}}\toprule",
            r"Test & Model & Set & $n$ & Cost & Acc. & Bound & Gap & $k$ & Boot & Within & All\\\midrule",
        ]
        prev = ""
        for r in items:
            cls = r["kind"]
            if cls != prev and prev:
                body.append(r"\addlinespace[2pt]")
            v = [
                names[cls] if cls != prev else "",
                r["model"].replace("Released EqR", "Rel. EqR"),
                r["cohort"],
                f"{r['n']:,}",
            ]
            for key in ("mean_cost", "acc", "upper", "gap", "k", "boot_lower", "panel_EB", "all_EB"):
                if key == "k":
                    v.append("cov." if r[key] == "cover" else r[key])
                else:
                    value = r[key]
                    v.append("$" + f"{value:.2f}" + "$")
            prev = cls
            body.append(" & ".join(v) + r"\\")
        body.append(r"\bottomrule\end{tabular*}\par\endgroup")
        (ROOT / "tables" / file).write_text("\n".join(body) + "\n")

    export(order[:5], "audit_maze.tex")
    # Both cohorts share the same comparison but have different qualified samples.
    body = [
        r"\begingroup\small\setlength{\tabcolsep}{1pt}\renewcommand{\arraystretch}{1.16}",
        r"\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}\toprule",
        r"&\multicolumn{5}{c}{Cohort 1}&\multicolumn{5}{c}{Cohort 2}\\",
        r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
        r"Model & $n$ & Gap & Boot & Within & All & $n$ & Gap & Boot & Within & All\\",
    ]
    for kind in order[5:]:
        body.append(r"\midrule\multicolumn{11}{@{}l}{\textit{" + names[kind] + r"}}\\")
        group = {(r["model"], r["cohort"]): r for r in rows if r["kind"] == kind}
        assert len(group) == 26
        for model in sorted({m for m, c in group}):
            v = [model.replace("Released EqR", "Rel. EqR")]
            for cohort in ("C1", "C2"):
                row = group[model, cohort]
                v.append(str(row["n"]))
                v.extend(
                    "$" + f"{row[col]+0.:.2f}" + "$"
                    for col in ("gap", "boot_lower", "panel_EB", "all_EB")
                )
            body.append(" & ".join(v) + r"\\")
    body.append(r"\bottomrule\end{tabular*}\par\endgroup")
    (ROOT / "tables" / "audit_forward.tex").write_text("\n".join(body) + "\n")


def main():
    test()
    inputs = list(panels())
    family = sum(p["T"] + 1 for p in inputs)
    assert family == 1422 and len(inputs) == len({p["id"] for p in inputs}) == 78
    out = [audit(p, family) for p in inputs]
    lookup = {(r["kind"], r["model"], r["cohort"]): choice for r, mu, choice in out}
    for r, mu, k in out:
        r["other_k_gap"] = ""
        if r["cohort"] in ("C1", "C2"):
            k2 = lookup[(r["kind"], r["model"], "C1" if r["cohort"] == "C2" else "C2")]
            r["other_k_gap"] = 100 * mu[k2]
            assert r["other_k_gap"] <= r["gap"] + 1e-8
    rows = [v[0] for v in out]
    with (ROOT / "tables/budget_audit.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    tex(rows)
    for key in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == key]
        print(
            key,
            len(sub),
            {
                k: sum(float(r[k]) > 1e-7 for r in sub if r[k] != "")
                for k in ["gap", "loo_min", "pct025", "boot_lower", "panel_EB", "all_EB", "other_k_gap"]
            },
        )


if __name__ == "__main__":
    main()
