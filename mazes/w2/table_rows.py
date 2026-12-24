"""Verify endpoint edits against archived W2 results."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ARMS = (
    "same",
    "far_2",
    "far_10",
    "near_10",
    "swap",
    "swap_far10",
    "swap_start_back10",
    "nearswap",
    "swap_far2",
    "swap_near2",
    "swap_two_far10",
    "swap_two_near10",
    "swap_nogoal",
)
EDITS = ("far_10", "near_10", "swap", "swap_far2", "swap_near2")
ROUNDS = (8, 24, 32)
PATH = 5
Z = 1.959963984540054
DRAWS, BOOT_SEED = 10_000, 20261206


def path_correct(boards, labels):
    """boards [n, T, 900], labels [n, 900] -> [n, T]"""
    return np.all((boards == PATH) == (labels == PATH)[:, None, :], axis=-1)


def mcnemar_exact_p(b, c):
    m = b + c
    if m == 0 or b == c:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2**m
    return min(1.0, 2 * tail)


def constrained_p21(b, c, n, d):
    """Maximum-likelihood p21 (cold only) under p12 - p21 = d."""
    lo, hi = max(0.0, -d), (1.0 - d) / 2.0
    if hi <= lo:
        return lo
    a = n - b - c

    def slope(p):
        s = (b / (p + d) if b else 0.0) + (c / p if c else 0.0)
        return s - (2 * a / (1 - 2 * p - d) if a else 0.0)

    eps = 1e-15
    x0, x1 = lo + eps * max(1.0, abs(lo)), hi - eps * max(1.0, abs(hi))
    if x1 <= x0 or slope(x0) <= 0:
        return lo
    if slope(x1) >= 0:
        return hi
    for _ in range(200):
        mid = 0.5 * (x0 + x1)
        if slope(mid) > 0:
            x0 = mid
        else:
            x1 = mid
    return 0.5 * (x0 + x1)


def score(b, c, n, d):
    p21 = constrained_p21(b, c, n, d)
    v = n * (2 * p21 + d - d * d)
    num = b - c - n * d
    if v <= 0:
        return 0.0 if num == 0 else math.copysign(math.inf, num)
    return num / math.sqrt(v)


def tango_interval(b, c, n):
    est = (b - c) / n

    def root(target, a, z):
        fa = score(b, c, n, a) - target
        if fa * (score(b, c, n, z) - target) > 0:
            return None
        for _ in range(200):
            mid = 0.5 * (a + z)
            fm = score(b, c, n, mid) - target
            if fa * fm <= 0:
                z = mid
            else:
                a, fa = mid, fm
        return 0.5 * (a + z)

    e = 1e-12
    lo = -1.0 if score(b, c, n, -1 + e) < Z else root(Z, -1 + e, est)
    hi = 1.0 if score(b, c, n, 1 - e) > -Z else root(-Z, est, 1 - e)
    return 100.0 * lo, 100.0 * hi


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cases", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--expected")
    ap.add_argument("--json")
    a = ap.parse_args()
    with np.load(a.cases, allow_pickle=False) as z:
        labels, avail = z["labels"], z["avail"].astype(bool)
    n_lay = len(labels)
    shards = sorted(Path(a.runs).glob("shard-*/trace.npz"))
    if not shards:
        sys.exit("no shards found")
    old = np.zeros((n_lay, 3, 900), np.uint8)
    warm = {e: np.zeros((n_lay, 32), bool) for e in EDITS}
    cold = {e: np.zeros((n_lay, 32), bool) for e in EDITS}
    far_tail = np.zeros((n_lay, 3, 900), np.uint8)  # warm far_10 boards at rounds 30..32
    far_late = np.zeros(n_lay, bool)  # warm far_10 correct at any of rounds 33..64
    seen = np.zeros(n_lay, bool)
    for p in shards:
        with np.load(p, allow_pickle=False) as z:
            ids = z["layout_ids"]
            if seen[ids].any():
                sys.exit(f"{p}: layouts stored twice")
            seen[ids] = True
            old[ids] = z["boards_old0"][:, 29:32]
            for e in EDITS:
                lab = labels[ids, ARMS.index(e)]
                warm[e][ids] = path_correct(z[f"boards_{e}"][:, :32], lab)
                cold[e][ids] = path_correct(z[f"boards_cold_{e}"][:, :32], lab)
            far = z["boards_far_10"]
            far_tail[ids] = far[:, 29:32]
            if far.shape[1] > 32:
                far_late[ids] = path_correct(far[:, 32:], labels[ids, ARMS.index("far_10")]).any(axis=1)
    if not seen.all():
        sys.exit(f"only {int(seen.sum())} of {n_lay} layouts are present")
    gate = np.all(old == labels[:, ARMS.index("same")][:, None, :], axis=(1, 2))
    rng = np.random.default_rng(BOOT_SEED)
    out = {"layouts": n_lay, "old_solve_gate": int(gate.sum()), "edits": {}}
    for e in EDITS:
        av = avail[:, ARMS.index(e)]
        el = gate & av
        n = int(el.sum())
        block = {
            "available": int(av.sum()),
            "eligible": n,
            "gate_fails_among_available": int((av & ~gate).sum()),
        }
        for t in ROUNDS:
            w, c = warm[e][el, t - 1], cold[e][el, t - 1]
            b, cc = int((w & ~c).sum()), int((~w & c).sum())
            lo, hi = tango_interval(b, cc, n)
            d = w.astype(np.int64) - c.astype(np.int64)
            draws = d[rng.integers(0, n, size=(DRAWS, n))].mean(axis=1) * 100.0
            block[f"R{t}"] = {
                "n": n,
                "warm": int(w.sum()),
                "cold": int(c.sum()),
                "warm_only": b,
                "cold_only": cc,
                "effect_pp": 100.0 * (b - cc) / n,
                "tango_ci95_pp": [lo, hi],
                "bootstrap_ci95_pp": [
                    float(np.percentile(draws, 2.5)),
                    float(np.percentile(draws, 97.5)),
                ],
                "mcnemar_exact_p": mcnemar_exact_p(b, cc),
            }
        out["edits"][e] = block
    el = gate & avail[:, ARMS.index("far_10")]
    wrong = el & ~warm["far_10"][:, 31]
    still = np.all(far_tail == far_tail[:, :1], axis=(1, 2))
    out["far_10_round32"] = {
        "wrong": int(wrong.sum()),
        "stuck": int((wrong & still).sum()),
        "stuck_later_correct_by_round_64": int((wrong & still & far_late).sum()),
    }

    print(f"layouts {n_lay}; old solve passes the gate on {out['old_solve_gate']}")
    print(
        "| edit | round | n | warm | cold | warm only / cold only | effect (pp) | Tango 95% | bootstrap 95% | p |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for e in EDITS:
        for t in ROUNDS:
            r = out["edits"][e][f"R{t}"]
            print(
                f"| {e} | {t} | {r['n']} | {r['warm']} | {r['cold']} | {r['warm_only']} / {r['cold_only']} | "
                f"{r['effect_pp']:+.2f} | [{r['tango_ci95_pp'][0]:+.2f}, {r['tango_ci95_pp'][1]:+.2f}] | "
                f"[{r['bootstrap_ci95_pp'][0]:+.2f}, {r['bootstrap_ci95_pp'][1]:+.2f}] | {r['mcnemar_exact_p']:.4f} |"
            )
    print("far_10, round 32:", out["far_10_round32"])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")

    if a.expected:
        exp = json.loads(Path(a.expected).read_text())
        bad, checked = [], 0

        def cmp(name, got, want, tol=0.0):
            nonlocal checked
            checked += 1
            if abs(got - want) > tol:
                bad.append(f"{name}: got {got}, expected {want}")

        cmp("old_solve_gate", out["old_solve_gate"], exp["old_solve_gate"])
        for e, eb in exp["edits"].items():
            mine = out["edits"][e]
            for k in ("available", "eligible"):
                cmp(f"{e} {k}", mine[k], eb[k])
            for t in ROUNDS:
                for k in ("n", "warm", "cold", "warm_only", "cold_only"):
                    cmp(f"{e} R{t} {k}", mine[f"R{t}"][k], eb[f"R{t}"][k])
                cmp(f"{e} R{t} effect", mine[f"R{t}"]["effect_pp"], eb[f"R{t}"]["effect_pp"], 1e-9)
                for i in (0, 1):
                    cmp(
                        f"{e} R{t} Tango bound {i}",
                        mine[f"R{t}"]["tango_ci95_pp"][i],
                        eb[f"R{t}"]["tango_ci95_pp"][i],
                        0.01,
                    )
        for k, v in exp.get("far_10_round32", {}).items():
            cmp(f"far_10 round 32 {k}", out["far_10_round32"][k], v)
        print(
            f"compared {checked} values with {a.expected}: {'ALL MATCH' if not bad else f'{len(bad)} MISMATCH'}"
        )
        for line in bad:
            print("  " + line)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
