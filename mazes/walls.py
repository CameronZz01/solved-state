"""Reconstruct both closures from an optional local Maze-Hard split."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from hard import NEIGHBORS

SOURCE_SHA = "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"
W = 30
V = W * W
INTERIOR = tuple(i for i in range(V) if len(NEIGHBORS[i]) == 4)


def bfs(graph, roots, banned=-1, stop=-1):
    """Four-neighbour edge distances and exact shortest-path counts (Python ints)."""
    queue = list(roots)
    d, ways = [-1] * V, [0] * V
    for i in queue:
        d[i], ways[i] = 0, 1
    for i in queue:
        if i == stop:  # All vertices one layer earlier have already been processed.
            break
        h = d[i] + 1
        for j in graph[i]:
            if j == banned:
                continue
            if d[j] == -1:
                d[j], ways[j] = h, ways[i]
                queue.append(j)
            elif d[j] == h:
                ways[j] += ways[i]
    return d, ways


def manhattan(u, v):
    return abs(u // W - v // W) + abs(u % W - v % W)


def wall_pair(q, graph, s, g, ds, ws, wg, A):
    # A mandatory cell is both the only vertex in its layer of A and the
    # intersection of all shortest routes. Check both characterizations.
    layers = [0] * (ds[g] + 1)
    for v in A:
        layers[ds[v]] += 1
    required = {v for v in A if ws[v] * wg[v] == ws[g]}
    assert required == {v for v in A if layers[ds[v]] == 1}
    choices = []
    for v in INTERIOR:
        if q[v] != " " or v not in required:
            continue
        d, w = bfs(graph, [s], banned=v, stop=g)
        if d[g] == -1:
            continue
        assert d[g] > ds[g]
        choices.append((d[g], w[g] > 1, -abs(2 * ds[v] - ds[g]), -v))
    if not choices:
        return None
    dist, multi, _, neg = max(choices)
    v = -neg
    # Position first, local degree and distance from S break spatial ties.
    u = min(
        (u for u in INTERIOR if q[u] == " " and ds[u] >= 0 and u not in A),
        key=lambda u: (manhattan(u, v), abs(len(graph[u]) - len(graph[v])), abs(ds[u] - ds[v]), u),
    )
    d, w = bfs(graph, [s], banned=u, stop=g)
    assert d[g] == ds[g] and w[g] == ws[g]
    return v, u, dist, multi


def check(csv_path, data):
    raw = csv_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, "Unexpected Maze-Hard test.csv"
    questions = [r["question"] for r in csv.DictReader(io.StringIO(raw.decode("utf-8")))]
    assert len(questions) == 1000 and np.array_equal(np.sort(data["idx"]), np.arange(32, 1000))
    for i, row in enumerate(data["idx"]):
        q = questions[row]
        s, g = q.index("S"), q.index("G")
        assert (s, g) == (data["start"][i], data["goal"][i])
        graph = [tuple(j for j in nbrs if q[j] != "#") for nbrs in NEIGHBORS]
        ds, ws = bfs(graph, [s])
        dg, wg = bfs(graph, [g])
        assert ds[g] == data["old_distance"][i] == data["sham_distance"][i]
        shortest = {v for v in range(V) if ds[v] >= 0 and ds[v] + dg[v] == ds[g]}
        pair = wall_pair(q, graph, s, g, ds, ws, wg, shortest)
        expected = (-1, -1, ds[g]) if pair is None else pair[:3]
        assert expected == (
            data["block_cell"][i],
            data["sham_cell"][i],
            data["block_distance"][i],
        ), row
    print("Matched both wall locations and shortest distances for 968 layouts.")
    return questions


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable validation.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with np.load(Path(__file__).resolve().parent / "data/hard.npz", allow_pickle=False) as archive:
        check(
            args.csv,
            {
                k: archive[k]
                for k in archive.files
                if k.endswith(("_distance", "_cell")) or k in ("idx", "start", "goal")
            },
        )
