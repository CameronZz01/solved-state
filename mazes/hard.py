"""Replay delayed checks for six Maze-Hard checkpoints from recorded runs."""

import hashlib

import numpy as np

CHECKPOINTS = [f"{name}{i}" for name in ("trm", "eqr") for i in range(3)]
NEIGHBORS = [
    tuple(j for j in (i - 30, i + 30, i - 1, i + 1) if 0 <= j < 900 and abs(i % 30 - j % 30) <= 1)
    for i in range(900)
]


def connected(marks, start, goal, distance):
    """A shortest path must reach the goal in exactly d steps using all d+1 cells."""
    remaining = set(np.flatnonzero(marks).tolist())
    remaining.add(goal)
    queue = [(start, 0)]
    for cell, step in queue:
        if cell == goal:
            return step == distance
        for j in NEIGHBORS[cell]:
            if j in remaining:
                remaining.remove(j)
                queue.append((j, step + 1))
    return False


def score_routes(data):
    result = np.empty_like(data["format"])
    # Format and optimal distances were computed against the original public maps.
    for j, arm in enumerate(data["arms"]):
        kind = arm.split("_")[0]
        lengths = data[kind + "_distance"]
        for i, length in enumerate(lengths):
            packed = data["path"][:, j, i]
            unique, index = np.unique(packed.reshape(-1, 113), axis=0, return_inverse=True)
            masks = np.unpackbits(unique, axis=1, count=900)
            start, goal = int(data["start"][i]), int(data["goal"][i])
            valid = (
                (masks.sum(1) == length - 1)
                & ~masks[:, start].astype(bool)
                & ~masks[:, goal].astype(bool)
            )
            if kind != "old" and data[kind + "_cell"][i] >= 0:
                valid &= masks[:, data[kind + "_cell"][i]] == 0
            for k in np.flatnonzero(valid):
                valid[k] = connected(masks[k], start, goal, length)
            correct = valid[index.reshape(packed.shape[:2])] & data["format"][:, j, i]
            result[:, j, i] = correct
    return result


def check_routes(data):
    np.testing.assert_array_equal(score_routes(data), data["correct"])


def gather(values, mask):
    """Average within layout over eligible streams before averaging layouts."""
    used = mask.any(0)
    return (values * mask).sum(0)[used] / mask.sum(0)[used]


def submit(score, correct, m):
    flags = score > 0
    flags[..., : m - 1] = False
    flags[..., -1] = True
    step = flags.argmax(-1)
    return np.take_along_axis(correct, step[..., None], axis=-1)[..., 0], step + 1


def interval(gaps, tag):
    seed = [20261219, int(hashlib.sha256(str(tag).encode()).hexdigest()[:8], 16)]
    rng = np.random.default_rng(seed)
    values, counts = np.unique(gaps, return_counts=True)
    boot = rng.multinomial(len(gaps), counts / counts.sum(), size=10000) @ values / len(gaps)
    return np.quantile(boot, [0.025, 0.975])


def summaries(data):
    assert data["arms"].tolist() == ["old", "block_R", "block_F", "sham_R", "sham_F"]
    assert np.array_equal(np.sort(data["idx"]), np.arange(32, 1000))
    assert data["correct"].shape == data["score"].shape == (9, 5, 968, 16)
    assert np.isfinite(data["score"]).all()
    for ck in CHECKPOINTS:
        rows = data["checkpoint"] == ck
        assert data["stream"][rows].tolist() == ([0] if ck.startswith("trm") else [0, 1])
        ok, q = data["correct"][rows], data["score"][rows]
        old, _ = submit(q[:, 0], ok[:, 0], 1)
        solved = ok[:, 0, :, -1]
        for arm, name, j in (("block", "on", 1), ("sham", "off", 3)):
            mask = solved & (data[arm + "_cell"] >= 0)
            for m in range(1, 17):
                kept, tr = submit(q[:, j], ok[:, j], m)
                fresh, tf = submit(q[:, j + 1], ok[:, j + 1], m)
                gaps = 100 * gather(kept.astype(int) - fresh.astype(int), mask)
                lo, hi = interval(gaps, (ck, arm, "stop", m))
                yield dict(
                    checkpoint=ck[:-1] + "_seed" + ck[-1],
                    wall=name,
                    mazes=mask.any(0).sum(),
                    runs=mask.sum(),
                    unchanged_mazes=old.shape[1],
                    unchanged_first_positive=100 * old.mean(),
                    unchanged_at_16=100 * solved.mean(),
                    m=m,
                    kept=100 * gather(kept, mask).mean(),
                    fresh=100 * gather(fresh, mask).mean(),
                    gap=gaps.mean(),
                    low95=lo,
                    high95=hi,
                    kept_updates=gather(tr, mask).mean(),
                    fresh_updates=gather(tf, mask).mean(),
                    ever_right_16=100 * gather(ok[:, j].any(-1), mask).mean(),
                )
