"""Run endpoint edits and store 32 updates per branch."""

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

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
)  # order of axis 1 in the case file
COLD = ("far_10", "near_10", "swap", "swap_far2", "swap_near2")  # edits that also get a cold arm
LONG = {"same", "far_10", "near_10", "cold_far_10", "cold_near_10"}  # 64 rounds; every other arm 32
SEED = 820242247  # per batch: SEED + 4 * (index of its first layout) + k; k = 0 old, 1 cold, 3 follow-up
BUILD_SEED = (
    20261127  # set before the model is built, as in our run; every tensor used is loaded afterwards
)
STEP_CHECK_SEEDS = (2026112955, 2026113037)
BATCH, SHARD = 8, 64
CASES_SHA256 = "d9d6651abb4114c630ae7b57a0d0f145ad26e33031e70a747ffa8d9e7c3eff1e"
SOURCE_SHA256 = {
    "models/eqr.py": "d6e08e3842f986719dd36ca3822b01457dd73b7a11c82c9b0da9053c8d437c28",
    "models/layers.py": "2e240dd815c79a8c93f0a8705cb3da1df14d8037b15accf02fc170e3497c3377",
    "models/sparse_embedding.py": "39fee8956e161237aa912fad17dd0fec6d49e8773dd7288986c6fe494514c8df",
    "models/common/__init__.py": "1b4775d7339087c114b9e5bb5df444acc648c89449d88e341e56b79b5455dd4e",
    "utils/printing.py": "ec66876c45638801f745bbbc9dca2defa85bd97fd83d76b3bceb56b648c49943",
    "utils/env.py": "02b1a3fdb082e008dde73f60193fa8360efae4ec4e93fa76cfd868cb49985fe6",
}


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def need(ok, message):
    if not ok:
        sys.exit(f"STOPPED: {message}")


class Solver:
    """The public EqR inference module with its two recurrent fields exposed, one outer round per step."""

    def __init__(self, repo, bundle, device):
        repo, bundle = Path(repo).resolve(), Path(bundle).resolve()
        for name, expected in SOURCE_SHA256.items():
            need(sha256(repo / name) == expected, f"{name} differs from the pinned EqR commit")
        spec = importlib.util.spec_from_file_location("load_w2", bundle / "load_w2.py")
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        torch.manual_seed(BUILD_SEED)
        model, self.arch = loader.load(repo, bundle / "eqr-portable.pt", "float32", batch_size=BATCH)
        self.weights_sha256 = loader.WEIGHTS_SHA256
        from models import eqr

        need(
            Path(eqr.__file__).resolve() == repo / "models" / "eqr.py",
            "another EqR implementation was imported",
        )
        self.device = torch.device(device)
        self.inner = model.to(self.device).eval().inner
        self.carry = eqr.LatentCarry
        self.prefix = self.inner.config.puzzle_emb_len
        self.seq = {"cos_sin": self.inner._cos_sin()}
        need(
            self.prefix == 16 and self.inner.L_level.noise_scale == 0.01,
            "unexpected prefix length or noise scale",
        )

    def batch(self, boards):
        tokens = torch.as_tensor(boards, dtype=torch.int32, device=self.device)
        return {
            "inputs": tokens,
            "puzzle_identifiers": torch.zeros(len(tokens), dtype=torch.int32, device=self.device),
        }

    def encode(self, boards):
        b = self.batch(boards)
        return self.inner._input_embeddings(b["inputs"], b["puzzle_identifiers"])

    def initial(self, n, seed):
        torch.manual_seed(seed)
        reset = torch.ones(n, dtype=torch.bool, device=self.device)
        return self.inner.reset_carry(reset, self.inner.empty_carry(n, device=self.device))

    def step(self, state, encoded):
        return self.carry(*self.inner.deep_recursion(state.z_H, state.z_L, encoded, self.seq))

    def decode(self, state):
        return self.inner.lm_head(state.z_H[:, self.prefix :]).float()

    def check_step(self, boards):
        """One round through our wrapper must equal one call of the public forward()."""
        state = self.initial(len(boards), STEP_CHECK_SEEDS[0])
        torch.manual_seed(STEP_CHECK_SEEDS[1])
        native, logits, _ = self.inner(state, self.batch(boards))
        torch.manual_seed(STEP_CHECK_SEEDS[1])
        ours = self.step(state, self.encode(boards))
        for name, a, b in (
            ("z_H", ours.z_H, native.z_H),
            ("z_L", ours.z_L, native.z_L),
            ("logits", self.decode(ours), logits),
        ):
            need(
                torch.equal(a, b) and bool(torch.isfinite(a).all()),
                f"step differs from the public forward: {name}",
            )


def rollout(solver, state, encoded, rounds):
    boards = []
    for _ in range(rounds):
        state = solver.step(state, encoded)
        boards.append(solver.decode(state).argmax(-1).to(torch.uint8))
    return state, torch.stack(boards, dim=1).cpu().numpy()


def run_batch(solver, inputs, labels, offset, check):
    n = len(inputs)
    seed = SEED + 4 * offset
    old, old_boards = rollout(solver, solver.initial(n, seed), solver.encode(inputs[:, 0]), 32)
    cold = solver.initial(n, seed + 1)
    data = {
        "boards_old0": old_boards,
        "gate0": (old_boards[:, -3:] == labels[:, 0, None]).all(axis=(1, 2)),
    }
    arms = [(name, old, name) for name in ARMS] + [("cold_" + name, cold, name) for name in COLD]
    for name, start, edit in arms:
        x = solver.encode(inputs[:, ARMS.index(edit)])
        torch.manual_seed(seed + 3)
        _, boards = rollout(solver, start, x, 64 if name in LONG else 32)
        data["boards_" + name] = boards
        if check and name in ("far_10", "cold_far_10"):
            # same start, same stream, shorter horizon: the first rounds must repeat exactly
            horizon = 32 if name == "far_10" else 24
            torch.manual_seed(seed + 3)
            _, again = rollout(solver, start, x, horizon)
            need(
                np.array_equal(boards[:, :horizon], again),
                f"{name} did not repeat over {horizon} rounds",
            )
    return data


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=512)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    need(a.start % SHARD == 0, "start must be a multiple of 64")
    cases_sha = sha256(a.cases)
    need(cases_sha == CASES_SHA256, "case file differs from the published sha256")
    with np.load(a.cases, allow_pickle=False) as z:
        inputs, labels = z["inputs"], z["labels"]
    need(
        inputs.shape == labels.shape == (len(inputs), len(ARMS), 900) and inputs.dtype == np.uint8,
        "unexpected case arrays",
    )
    stop = min(a.stop, len(inputs))
    solver = Solver(a.repo, a.bundle, a.device)
    solver.check_step(inputs[a.start : a.start + BATCH, 0])
    env = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": a.device,
        "platform": platform.platform(),
        "dtype": "float32",
        "noise_scale": float(solver.inner.L_level.noise_scale),
    }
    out = Path(a.out)
    for first in range(a.start, stop, SHARD):
        folder = out / f"shard-{first:03d}"
        if (folder / "trace.npz").exists() or (folder / "trace.json").exists():
            print(f"shard-{first:03d}: output exists, left untouched", flush=True)
            continue
        last, began, parts = min(stop, first + SHARD), time.monotonic(), {}
        for o in range(first, last, BATCH):
            data = run_batch(solver, inputs[o : o + BATCH], labels[o : o + BATCH], o, check=(o == first))
            for k, v in data.items():
                parts.setdefault(k, []).append(v)
            print(
                f"layouts {min(o + BATCH, last)}/{stop} ({time.monotonic() - began:.0f} s in this shard)",
                flush=True,
            )
        arrays = {k: np.concatenate(v) for k, v in parts.items()}
        arrays["layout_ids"] = np.arange(first, last, dtype=np.int64)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "trace.partial.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(folder / "trace.npz")
        meta = {
            "status": "COMPLETE",
            "weights_sha256": solver.weights_sha256,
            "cases_sha256": cases_sha,
            "script_sha256": sha256(__file__),
            "layout_offset": first,
            "layout_stop": last,
            "seeds": "manual_seed(820242247 + 4*o + k), o = first layout of the batch; k 0 old, 1 cold, 3 follow-up",
            "batch": BATCH,
            "rounds": {k: int(v.shape[1]) for k, v in arrays.items() if v.ndim == 3},
            "environment": env,
            "elapsed_seconds": round(time.monotonic() - began, 1),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "trace_sha256": sha256(folder / "trace.npz"),
        }
        (folder / "trace.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"shard-{first:03d}: saved, {meta['elapsed_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
