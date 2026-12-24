"""Run an ICS checkpoint on the two Maze-Hard closures using local assets."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import hard
import walls

ROOT = Path(__file__).resolve().parent
BATCH = 32


def verify(folder, files):
    for name, expected in files.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected file digest for {name}")


def boards(questions, data):
    code = dict(zip("# SG", (1, 2, 3, 4)))
    old = np.array([[code[c] for c in questions[i]] for i in data["idx"]], dtype=np.uint8)
    targets = {"old": old}
    for name in ("block", "sham"):
        g = old.copy()
        cells = data[name + "_cell"]
        rows = np.flatnonzero(cells >= 0)
        assert np.all(g[rows, cells[rows]] == 2)
        g[rows, cells[rows]] = 1
        targets[name] = g
    return targets


def rollout(torch, model, trm, board, seed, initial):
    torch.manual_seed(seed)
    x = torch.as_tensor(board, dtype=torch.int32, device="cuda:0")
    ids = torch.zeros(len(x), dtype=torch.int32, device=x.device)
    if isinstance(initial, int):
        torch.manual_seed(initial)
        state = model.initial_state(len(x)) if trm else model.initial_state(len(x), None)
    else:
        state = tuple(a.clone() for a in initial)
    torch.manual_seed(seed)
    pred, score, finite = [], [], []
    for _ in range(16):
        h, l, logits, q = model.segment(*state, x, ids) if trm else model.step(*state, x, None)
        state = (h, l)
        assert logits.shape == (BATCH, 900, 6) and q.shape == (BATCH,)
        pred.append(logits.argmax(-1).byte())
        score.append(q.float())
        finite.append(torch.isfinite(logits).all() & torch.isfinite(q).all())
    assert bool(torch.stack(finite).all())
    return (
        torch.stack(pred, 1).cpu().numpy(),
        torch.stack(score, 1).cpu().numpy(),
        state,
        torch.cuda.get_rng_state(),
    )


def process(targets, data, stream, play):
    n = len(data["idx"])
    result = {
        k: data[k]
        for k in (
            "arms",
            "idx",
            "start",
            "goal",
            "block_cell",
            "sham_cell",
            "old_distance",
            "block_distance",
            "sham_distance",
        )
    }
    shape = (1, 5, n, 16)
    result.update(
        score=np.empty(shape, np.float32),
        format=np.empty(shape, bool),
        path=np.empty((*shape, 113), np.uint8),
    )
    for offset in range(0, n, BATCH):
        rows = np.arange(offset, min(offset + BATCH, n))
        ids = np.pad(rows, (0, BATCH - len(rows)), mode="edge")
        base = 31709000 + stream * 100000 + 10 * offset
        old = targets["old"][ids]
        pred, q, kept, _ = play(old, base + 1, base)
        for j, arm in enumerate(data["arms"]):
            name = arm.split("_")[0]
            x = targets[name][ids]
            if name != "old":
                fresh = arm.endswith("_F")
                pred, q, _, rng = play(x, base + 2, base + 3 if fresh else kept)
                if fresh:
                    assert np.array_equal(rng, control)
                else:
                    control = rng
            valid = ((pred == x[:, None, :]) | ((x[:, None, :] == 2) & (pred == 5))).all(2)
            result["format"][0, j, rows] = valid[: len(rows)]
            result["path"][0, j, rows] = np.packbits(pred[: len(rows)] == 5, axis=-1)
            result["score"][0, j, rows] = q[: len(rows)]
    result["correct"] = hard.score_routes(result)
    return result


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable validation.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unit", choices=hard.CHECKPOINTS)
    parser.add_argument("stream", type=int, choices=(0, 1))
    for name in ("ics", "weights", "csv"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    trm = args.unit.startswith("trm")
    if trm and args.stream:
        parser.error("TRM only has stream 0")
    if args.out and args.out.exists():
        parser.error("Choose a new output file")
    pins = json.loads((ROOT / "pins.json").read_text())
    verify(args.ics, pins["source"])
    verify(args.weights, pins["weights"][args.unit])
    with np.load(ROOT / "data/hard.npz", allow_pickle=False) as z:
        data = dict(z)
    targets = boards(walls.check(args.csv, data), data)
    if args.check_only:
        print("Verified source, checkpoint and input maps.")
        return

    import torch

    sys.path.insert(0, str(args.ics.resolve()))
    if trm:
        from ics.trm.model import load_trm as load
    else:
        from ics_baselines.eqr.model import load_eqr as load
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    with torch.inference_mode():
        model = load(args.weights, torch.device("cuda:0"), "bfloat16")

        def play(x, seed, init):
            return rollout(torch, model, trm, x, seed, init)

        result = process(targets, data, args.stream, play)
    run = (data["checkpoint"] == args.unit) & (data["stream"] == args.stream)
    assert run.sum() == 1
    result.update(checkpoint=data["checkpoint"][run], stream=data["stream"][run])
    with args.out.open("xb") as f:
        np.savez_compressed(f, **result)
    for k in ("path", "format", "correct", "score"):
        diff = result[k] != data[k][run]
        if k == "path":
            diff = diff.any(-1)
        print(f"{k}: {diff.sum()} / {diff.size} predictions differ from archive")


if __name__ == "__main__":
    main()
