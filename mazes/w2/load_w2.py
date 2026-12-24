"""Load the Maze-Unique W2 checkpoint with EMA tensors."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch

WEIGHTS_SHA256 = "c3ab237e7f2542b86e75123dffee27d5c8eb63561afc4a45eb853304d070a250"
MODEL_CODE_SHA256 = "d6e08e3842f986719dd36ca3822b01457dd73b7a11c82c9b0da9053c8d437c28"
PREFIX = "_orig_mod.model.inner."  # key prefix of the training wrapper (torch.compile + loss head)


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load(repo, weights, dtype="float32", batch_size=8):
    """Return the EqR model with W2's EMA weights (the puzzle embedding, which has no EMA copy, from the base)."""
    if sha256(weights) != WEIGHTS_SHA256:
        sys.exit("weights file differs from the published sha256")
    model_py = Path(repo).resolve() / "models" / "eqr.py"
    if sha256(model_py) != MODEL_CODE_SHA256:
        sys.exit("models/eqr.py differs from the pinned EqR commit")
    sys.path.insert(0, str(model_py.parents[1]))
    from models import eqr  # noqa: E402

    obj = torch.load(weights, weights_only=True, map_location="cpu")
    arch = obj["config"]["arch"]
    model = eqr.EqRModel(
        {**arch, "batch_size": batch_size, "seq_len": 900, "vocab_size": 6, "forward_dtype": dtype}
    ).eval()
    merged = obj["model"] | obj["ema"]["shadow"]
    model.inner.load_state_dict({k.removeprefix(PREFIX): t for k, t in merged.items()}, strict=True)
    return model, arch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", default=str(Path(__file__).with_name("eqr-portable.pt")))
    ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    a = ap.parse_args()
    model, arch = load(a.repo, a.weights, a.dtype)
    n = sum(p.numel() for p in model.parameters())
    print(
        f"W2 loaded strictly: {n} parameters; width {arch['hidden_size']}, noise_scale {arch['noise_scale']}, "
        f"lambda {arch['lambda_']}, forward dtype {a.dtype}"
    )


if __name__ == "__main__":
    main()
