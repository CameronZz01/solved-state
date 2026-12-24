"""Recompute the two component tables from the masked per-flow classes.
Each uint8 array indexes flow, target position and step. Bits 0..2 are
0 other / 1 target / 2 first source / 3 second source. Bit 3 marks q>0.
Only positions with the Boolean mask are eligible. Excluded runs are zeroed.
"""

from pathlib import Path
import hashlib, csv
import numpy as np

base = Path(__file__).resolve().parents[1]
(base / "tables").mkdir(exist_ok=True)


def limits(v, ids, key, cluster=False):
    axis = "batch" if cluster else "target"
    salt = int(hashlib.sha256((key + "/" + axis).encode()).hexdigest()[:8], 16)
    r = np.random.Generator(np.random.PCG64([20261219, salt]))
    _, pos, n = np.unique(ids // 64 if cluster else ids, return_inverse=True, return_counts=True)
    k = len(n)
    bygroup = np.bincount(pos, weights=v)
    out = []
    for _ in range(40):
        ix = r.integers(k, size=(250, k))
        out.append(bygroup[ix].sum(1) / n[ix].sum(1))
    return np.percentile(np.concatenate(out), [2.5, 97.5])


def fmt(v, dp=2):
    return f"{v:.{dp}f}" if v >= 0 else f"$-{abs(v):.{dp}f}$"


def table(name, head, rows):
    tex = (
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"
        + "r" * (len(head) - 1)
        + r"@{}}\toprule"
        + "\n"
    )
    tex += " & ".join(head) + r" \\\midrule" + "\n"
    for row in rows:
        tex += " & ".join(row) + r" \\" + "\n"
    tex += r"\bottomrule\end{tabular*}" + "\n"
    (base / "tables" / (name + ".tex")).write_text(tex)


with np.load(base / "data/components.npz", allow_pickle=False) as z:
    first = []
    second = []
    third = []
    forth = []
    all_rows = []
    for f, model in [("eqr", "EqR"), ("trm", "TRM"), ("hrm", "HRM")]:
        for seed in range(1 if f == "hrm" else 3):
            for b in ("b1", "b2"):
                for design in ("B", "A") if f != "hrm" else ("B",):
                    key = f"{b}_{f}{seed}_{design}_"
                    mask = z[key + "mask"]
                    ix = mask.sum(0) > 0
                    ids = np.flatnonzero(ix)

                    def per(x):
                        return 100.0 * (x * mask).sum(0)[ix] / mask.sum(0)[ix]

                    def hit(t):
                        return z[key + t] & 7

                    def correct(t):
                        return per(hit(t)[:, :, -1] == 1)

                    def val(t):
                        return fmt(correct(t).mean())

                    def src(t):
                        return fmt(per(hit(t)[:, :, -1] == 2).mean())

                    for name in z.files:
                        if not name.startswith(key) or name == key + "mask":
                            continue
                        t = name[len(key) :]
                        a = hit(t)
                        end = np.where((z[name] & 8) > 0, np.arange(16), 15).min(-1)
                        picked = np.take_along_axis(a, end[..., None], -1)[..., 0]
                        lab = (
                            1
                            if t.startswith(("a_", "b_"))
                            else (3 if t.startswith("c16_") or t == "s16" else 2)
                        )
                        all_rows.append(
                            [
                                b,
                                f,
                                seed,
                                design,
                                t,
                                len(ids),
                                mask.sum(),
                                per(a[:, :, -1] == lab).mean(),
                                per(picked == lab).mean(),
                                per(end + 1).mean() / 100,
                            ]
                        )
                    row = [model + (" " + str(seed) if f != "hrm" else ""), b[1], str(len(ids))]
                    if design == "A":
                        forth.append(
                            row
                            + [val(t) for t in ["a_0_0", "a_1_1", "a_1_0", "a_0_1"]]
                            + [src(t) for t in ["ca_1_1", "ca_1_0", "ca_0_1"]]
                        )
                        continue
                    v = correct("b_16_1") - correct("b_1_16")
                    labs = f"{b}_{f}_seed{seed}/B"

                    def ci(flag):
                        return "[" + ", ".join(fmt(x) for x in limits(v, ids, labs, flag)) + "]"

                    first.append(
                        row
                        + [val(t) for t in ["b_0_0", "b_1_1", "b_16_16", "b_16_1", "b_1_16"]]
                        + [fmt(v.mean()), ci(False), ci(True)]
                    )
                    y, w, r, t = [correct(k) for k in ("b_1_1", "b_16_16", "b_16_1", "b_1_16")]
                    u1 = hit("b_16_1")[:, :, -1] == 1
                    u2 = hit("b_16_16")[:, :, -1] == 1
                    second.append(
                        row[:2]
                        + list(
                            map(
                                fmt,
                                [
                                    (r - y).mean(),
                                    (w - t).mean(),
                                    (t - y).mean(),
                                    (w - r).mean(),
                                    (w - r - t + y).mean(),
                                    per(~u1 & u2).mean(),
                                    per(u1 & ~u2).mean(),
                                    per(u1 != u2).mean(),
                                ],
                            )
                        )
                    )
                    third.append(
                        row[:2]
                        + [val("b_" + k) for k in ["0_0", "1_0", "16_0", "0_1", "0_16"]]
                        + [
                            fmt(per(hit("b_16_1")[:, :, -1] == 3).mean()),
                            fmt(per(hit("b_1_16")[:, :, -1] == 2).mean()),
                        ]
                    )
table(
    "component_cross",
    [
        "Model",
        "Set",
        "$n$",
        "Fresh",
        "$1,1$",
        "$16,16$",
        "$16,1$",
        "$1,16$",
        "$C$",
        "Target CI",
        "Batch CI",
    ],
    first,
)
table(
    "component_effects",
    [
        "Model",
        "Set",
        r"$\Delta H|L_1$",
        r"$\Delta H|L_{16}$",
        r"$\Delta L|H_1$",
        r"$\Delta L|H_{16}$",
        "$I$",
        "Gain",
        "Loss",
        "Either",
    ],
    second,
)
table(
    "component_reset",
    [
        "Model",
        "Set",
        "Fresh",
        "$1,0$",
        "$16,0$",
        "$0,1$",
        "$0,16$",
        r"Source $16$ at $(16,1)$",
        r"Source $1$ at $(1,16)$",
    ],
    third,
)
table(
    "component_one",
    ["Model", "Set", "$n$", "Fresh", "Both", "High", "Low", "Same, both", "Same, high", "Same, low"],
    forth,
)
assert len(all_rows) == 334
with (base / "tables/component_audit.csv").open("w", newline="") as g:
    out = csv.writer(g)
    out.writerow(
        [
            "cohort",
            "family",
            "seed",
            "design",
            "arm",
            "targets",
            "flows",
            "fixed16_pct",
            "q_accuracy_pct",
            "q_steps",
        ]
    )
    out.writerows(all_rows)
print("Component replay checked", len(all_rows), "arm summaries")
