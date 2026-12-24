"""Reconstruct edited tree mazes and estimate paired and layout-level contrasts."""

import hashlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
EDITS = {
    "near_10": "In 10",
    "far_10": "Out 10",
    "swap_far2": "Door + out 2",
    "swap_near2": "Door + in 2",
    "swap": "Door",
}
# Historical screening counts (out of 96), separate from the 2,560 new layouts.
SCREEN = {
    "W1": 91,
    "W2": 89,
    "P255978143": 66,
    "P397591202": 48,
    "P582416338": 23,
    "P675253882": 46,
}


def submission(positive, m, cap=32):
    window = positive[:, m - 1 : cap]
    fired = window.any(axis=1)
    return np.where(fired, m + window.argmax(axis=1), cap), ~fired


def score(indicator, rounds):
    return 100.0 * indicator[np.arange(len(rounds)), rounds - 1]


def resample_tag(weight, edit, unit, ids):
    ordered = ",".join("-".join(map(str, pair)) for pair in ids)
    return f"maze3|{weight}|{edit}|{unit}|{hashlib.sha256(ordered.encode()).hexdigest()}"


def estimates(columns, ids, tag):
    """Preserve both directions and all starts in each of 10,000 resamples."""
    seed = [20261218, int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)]
    rng = np.random.Generator(np.random.PCG64(seed))
    values = np.column_stack([np.asarray(v, float)[ids].mean(axis=1) for v in columns.values()])
    n = len(ids)
    boot = np.empty((10000, len(columns)))
    offsets = n * np.arange(500)[:, None]
    for i in range(0, len(boot), 500):
        idx = rng.integers(0, n, (500, n))
        counts = np.bincount((idx + offsets).ravel(), minlength=500 * n).reshape(500, n)
        boot[i : i + 500] = counts.astype(float) @ values / n
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0, method="linear")
    out = {}
    for name, point, low, high in zip(columns, values.mean(axis=0), lo, hi):
        out[name] = point
        out[name + "_lo"] = low
        out[name + "_hi"] = high
    return out


def ids_for(partner, eligible):
    rows = np.arange(len(partner))
    ok = partner >= 0
    assert ((partner >= -1) & (partner < len(rows))).all()
    assert eligible[ok].all() and (partner[ok] != rows[ok]).all()
    np.testing.assert_array_equal(partner[partner[ok]], rows[ok])
    first = rows[partner > rows]
    return np.column_stack((first, partner[first]))


def measurements(data, wi, ei, unit, m):
    cols = {}
    starts = ["R", "F"]
    if unit == "pair":
        starts += ["U"] + (["F2"] if wi < 2 else [])
    for s in starts:
        board = data["board_" + s][wi, ei]
        pos = data["positive_" + s][wi, ei]
        t, fallback = submission(pos, m)
        cols["acc_" + s] = score(board, t)
        cols["rounds_" + s] = t
        if m == 5 and s in ("R", "F"):
            cols["route_" + s] = score(data["route_" + s][wi, ei], t)
            cols["fallback_" + s] = 100.0 * fallback
            t16, _ = submission(pos, m, 16)
            cols["acc16_" + s] = score(board, t16)
            cols["rounds16_" + s] = t16
            for k in (5, 8, 32):
                cols[f"fixed{k}_" + s] = 100.0 * board[:, k - 1]
    for field in list(cols):
        metric, start = field.rsplit("_", 1)
        if start != "F":
            suffix = "diff" if start == "R" else start + "_diff"
            cols[metric + "_" + suffix] = cols[field] - cols[metric + "_F"]
    return cols


def summaries(data):
    weights, edits = data["weights"].tolist(), data["edits"].tolist()
    assert weights == list(SCREEN) and edits == list(EDITS)
    assert data["source_ok"].shape == (6, 2560, 3)
    for wi, weight in enumerate(weights):
        gate = data["source_ok"][wi].all(axis=1)
        for ei, edit in enumerate(edits):
            eligible = gate & data["feasible"][ei]
            units = {"pair": ids_for(data["partner"][wi, ei], eligible)}
            if edit == "near_10":
                units["layout"] = np.flatnonzero(eligible)[:, None]
            for unit, ids in units.items():
                # The same bootstrap indices apply at both minimum rounds.
                cols = {
                    f"m{m}_{k}": v
                    for m in (1, 5)
                    for k, v in measurements(data, wi, ei, unit, m).items()
                }
                stats = estimates(cols, ids, resample_tag(weight, edit, unit, ids))
                for m in (1, 5):
                    row = dict(
                        weight=weight, edit=edit, unit=unit, m=m, n_units=len(ids), n_rows=ids.size
                    )
                    row.update({k[3:]: v for k, v in stats.items() if k.startswith(f"m{m}_")})
                    row.update(
                        screen=SCREEN[weight],
                        eligible_sources=int(gate.sum()),
                        feasible=int(data["feasible"][ei].sum()),
                        eligible_edit=int(eligible.sum()),
                    )
                    yield row


def solve(x):
    """Check the passage graph is a tree and label the interior of the unique path."""
    assert x.shape == (900,) and np.all((x >= 1) & (x <= 4))
    (start,) = np.flatnonzero(x == 3).tolist()
    (goal,) = np.flatnonzero(x == 4).tolist()
    parent = {start: None}
    seen = [start]
    for i in seen:
        for j in (i - 30, i + 30, i - 1, i + 1):
            if not 0 <= j < 900 or abs(i % 30 - j % 30) > 1 or x[j] == 1 or j == parent[i]:
                continue
            assert j not in parent, "cycle"
            parent[j] = i
            seen.append(j)
    assert len(seen) == np.count_nonzero(x != 1) and goal in parent, "disconnected"
    y = x.copy()
    a = parent[goal]
    while a != start:
        y[a] = 5
        a = parent[a]
    return y


def partners(mask, available, tag):
    """Set tag before inference, and pass the NEW model's original solve mask."""
    mask = np.asarray(mask, bool)
    assert mask.ndim == 1 and np.asarray(available).shape == (len(mask), 5)
    p = np.full((len(mask), 5), -1, np.int32)

    def draw(layer, subset, columns):
        indices = np.flatnonzero(mask & subset)
        seq = sorted(
            indices, key=lambda r: hashlib.sha256(f"{tag}|{layer}|{r}".encode("ascii")).digest()
        )
        for a, b in zip(seq[::2], seq[1::2]):
            for k in columns:
                p[a, k], p[b, k] = b, a

    for nm, m, n in [("goal10", 0, 1), ("door2", 3, 2)]:
        x, y = available[:, m], available[:, n]
        draw(nm + "_both", x & y, [m, n])
        draw(nm + "_near_only", x & ~y, [m])
        draw(nm + "_far_only", y & ~x, [n])
    draw("swap", available[:, 4], [4])
    return p


def tasks():
    c = "b3"
    with np.load(DATA / "maze_third.npz", allow_pickle=False) as z:
        x = z[c + "_inputs"]
        loc = z[c + "_positions"]
        v = z[c + "_values"]
        avail = loc[:, :, 0] >= 0
        sols = np.stack([solve(g) for g in x])
        newx = np.zeros((len(x), 5, 900), np.uint8)
        newy = np.zeros_like(newx)
        for i, j in zip(*np.where(avail)):
            g = x[i].copy()
            valid = loc[i, j] >= 0
            g[loc[i, j, valid]] = v[i, j, valid]
            y = solve(g)
            assert ((y == 5).sum() - (sols[i] == 5).sum()) == (-10, 10, 2, -2, 0)[j]
            assert np.array_equal(y == 5, sols[i] == 5) == (j == 4)
            newx[i, j] = g
            newy[i, j] = y
        for a, name in [(sols, "old"), (newx, "x"), (newy, "y")]:
            assert hashlib.sha256(a.tobytes()).hexdigest() == str(z[c + "_sha_" + name])
        return dict(
            original=x,
            original_answer=sols,
            target=newx,
            target_answer=newy,
            available=avail,
            names=np.array(list(EDITS)),
        )


def grids(z, key, initial):
    a = np.cumsum(z[key], axis=1, dtype=np.uint8) + initial[:, None, :]
    assert hashlib.sha256(a.tobytes()).hexdigest() == str(z[key + "_sha"])
    return a


def check_tasks(data):
    task = tasks()
    av = task["available"]
    assert av.shape == (2560, 5) and av.sum() == 10610
    assert np.array_equal(av, data["feasible"].T)
    for wi, w in enumerate(data["weights"]):
        partner = partners(data["source_ok"][wi].all(1), av, "b3_" + w)
        assert np.array_equal(partner, data["partner"][wi].T), w
        if w not in ("W1", "W2"):
            continue
        e = list(EDITS).index("near_10")
        with np.load(DATA / f"shortening_{w}.npz", allow_pickle=False) as z:
            old = grids(z, "old", task["original"])
            src = (old == task["original_answer"][:, None, :]).all(2)
            assert np.array_equal(src, data["source_ok"][wi])
            for arm in ("R", "F", "U"):
                pred = grids(z, arm, task["target"][:, e])
                target = task["target_answer"][:, e, None, :]
                rows = partner[:, e] >= 0 if arm == "U" else av[:, e] & src.all(1)
                q = z[arm + "_q"]
                assert np.isfinite(q[rows]).all()
                for key, actual in [
                    ("board", (pred == target).all(2)),
                    ("route", ((pred == 5) == (target == 5)).all(2)),
                    ("positive", q > 0),
                ]:
                    np.testing.assert_array_equal(actual[rows], data[key + "_" + arm][wi, e, rows])
                del pred
