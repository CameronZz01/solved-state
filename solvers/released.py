from __future__ import annotations
import hashlib
import sys
from pathlib import Path
import numpy as np


import collections, typing

EQR_CKPT_SHA = "258b1f0a90003a2db0de0c8df7831683ffce00de295ed4bba15dc8e599920d26"

SOURCE_SHA = {
    "models/eqr.py": "d6e08e3842f986719dd36ca3822b01457dd73b7a11c82c9b0da9053c8d437c28",
    "models/layers.py": "2e240dd815c79a8c93f0a8705cb3da1df14d8037b15accf02fc170e3497c3377",
    "models/sparse_embedding.py": "39fee8956e161237aa912fad17dd0fec6d49e8773dd7288986c6fe494514c8df",
    "models/common/__init__.py": "1b4775d7339087c114b9e5bb5df444acc648c89449d88e341e56b79b5455dd4e",
    "utils/printing.py": "ec66876c45638801f745bbbc9dca2defa85bd97fd83d76b3bceb56b648c49943",
}

COLD_OFFSET, FOLLOW_OFFSET, SEED_BLOCK = 20000, 10000, 30000

NATIVE = 0.5

OLD, OLD_RUN, CAPTURE_LIMIT, FOLLOW, BATCH = 16, 32, 16, 32, 64


def sha(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def need(ok, msg):
    if not ok:
        raise SystemExit(f"REFUSED: {msg}")


def eqr_model(torch, code: Path, checkpoint: Path):
    if checkpoint.is_dir():
        root = checkpoint if (checkpoint / "eqr.pth").is_file() else checkpoint / "sudoku-extreme"
        checkpoint = root / "eqr.pth"
    need(sha(checkpoint) == EQR_CKPT_SHA, "unexpected Sudoku checkpoint")
    for rel, want in SOURCE_SHA.items():
        need(sha(code / rel) == want, f"unexpected EqR implementation file: {rel}")
    sys.path.insert(0, str(code.resolve()))
    from models.eqr import EqRModel, NoisyReasoningModule

    need(
        Path(sys.modules[EqRModel.__module__].__file__).resolve() == code.resolve() / "models/eqr.py",
        "Unexpected EqR import",
    )
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode

    safe = [
        DictConfig,
        ListConfig,
        Metadata,
        ContainerMetadata,
        AnyNode,
        collections.defaultdict,
        dict,
        list,
        int,
        typing.Any,
    ]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arch = dict(ckpt["config"]["arch"])
    cfg = dict(
        arch,
        batch_size=BATCH,
        seq_len=81,
        vocab_size=11,
        forward_dtype="float32",
        noise_scale=NATIVE,
        H_init_std=1.0,
        L_init_std=1.0,
    )
    model = EqRModel(cfg).eval()
    stem = "_orig_mod.model.inner."
    weights = {k.removeprefix(stem): v for k, v in ckpt["model"].items()}
    weights.update({k.removeprefix(stem): v for k, v in ckpt["ema"]["shadow"].items()})
    model.inner.load_state_dict(weights, strict=True)
    noisy = [m for m in model.inner.modules() if isinstance(m, NoisyReasoningModule)]
    need(
        len(noisy) == 1 and noisy[0] is model.inner.L_level,
        "expected exactly one noisy module (L_level)",
    )
    need(model.inner.L_level.noise_scale == NATIVE, "native noise not set")
    return model.inner, {
        "H_cycles": arch.get("H_cycles"),
        "L_cycles": arch.get("L_cycles"),
        "mlp_t": arch.get("mlp_t"),
        "lambda_": model.inner.L_level.lambda_,
    }


def batch_seed(stream: int, bi: int) -> int:
    return stream + 1000 * (bi % 10) + SEED_BLOCK * (bi // 10)


LOGIT_ARMS = ("R_H", "C_H")
L1_ARMS = (("R_H", "SH"), ("F", "cold"))
SAME_ARMS = (("C_H", "SH", 4),)


def depth_batch(torch, model, dev, xo, xn, seed, at):
    T = torch
    b = len(xo)
    ids = T.zeros(b, dtype=T.int32, device=dev)
    tens = lambda a: {
        "inputs": T.tensor(np.ascontiguousarray(a), dtype=T.int32, device=dev),  # noqa: E731
        "puzzle_identifiers": ids,
    }
    old_in, new_in = tens(xo), tens(xn)
    every = T.ones(b, dtype=T.bool, device=dev)
    module = model.L_level

    def rng_state():
        return T.cuda.get_rng_state(dev) if dev.type == "cuda" else T.get_rng_state()

    def initial(s):
        T.manual_seed(s)
        return model.reset_carry(every, model.empty_carry(b, device=dev))

    def copy(st):
        return type(st)(st.z_H.clone(), st.z_L.clone())

    def pick(mask, new, old):
        m = T.from_numpy(np.ascontiguousarray(mask)).to(dev)
        f = lambda n, o: T.where(m.view(-1, *([1] * (n.dim() - 1))), n, o)  # noqa: E731
        return type(new)(f(new.z_H, old.z_H), f(new.z_L, old.z_L))

    def rounds(inputs, state, depth, noise, keep_logits1):
        T.manual_seed(noise)
        carry = copy(state)
        dec = np.empty((b, depth, 81), np.uint8)
        q = np.empty((b, depth), np.float32)
        l1 = None
        for r in range(depth):
            carry, logits, qh = model(carry, inputs)
            dec[:, r] = logits.argmax(-1).to(T.uint8).cpu().numpy()
            q[:, r] = qh.float().cpu().numpy()
            if r == 0 and keep_logits1:
                l1 = logits.float().cpu().numpy()
        return dec, q, l1

    def digest(st):
        h = hashlib.sha256()
        for k in sorted(st):
            for t in (st[k].z_H, st[k].z_L):
                h.update(k.encode())
                h.update(t.contiguous().view(T.uint8).cpu().numpy().tobytes())
        return h.hexdigest()

    need(module.noise_scale == NATIVE, f"{at}: level")
    out = {}
    carry = copy(initial(seed))  # the old puzzle, one stream, 32 rounds
    dec = np.empty((b, OLD_RUN, 81), np.uint8)
    q = np.empty((b, OLD_RUN), np.float32)
    H = np.zeros(b, np.int16)
    keep, SH, SH4 = {}, None, None
    for t in range(1, OLD_RUN + 1):
        carry, logits, qh = model(carry, old_in)
        dec[:, t - 1] = logits.argmax(-1).to(T.uint8).cpu().numpy()
        q[:, t - 1] = qh.float().cpu().numpy()
        if SH is None:
            SH, SH4 = copy(carry), copy(carry)
        if t <= CAPTURE_LIMIT:
            new = (H == 0) & (q[:, t - 1] > 0)
            H[new] = t
            SH = pick(new, carry, SH)
        SH4 = pick((H > 0) & (H.astype(np.int64) + 4 == t), carry, SH4)
        if t in (8, 16, 32):
            keep[t] = copy(carry)
    un = H == 0
    st = {
        "SH": pick(un, keep[16], SH),
        "SH4": pick(un, keep[16], SH4),
        "S8": keep[8],
        "S16": keep[16],
        "S32": keep[32],
    }
    out["old"], out["old_q"], out["H"] = dec, q, H
    st["cold"] = initial(seed + COLD_OFFSET)
    hs = digest(st)
    states = []

    def follow(arm, inputs, start, depth):
        d, qq, l1 = rounds(inputs, st[start], depth, seed + FOLLOW_OFFSET, arm in LOGIT_ARMS)
        states.append((depth, rng_state()))
        out[arm], out[arm + "_q"] = d, qq
        if l1 is not None:
            out["logits1_" + arm] = l1

    for arm, start in L1_ARMS:
        follow(arm, new_in, start, FOLLOW)
    for arm, start, depth in SAME_ARMS:
        follow(arm, old_in, start, depth)
    need(digest(st) == hs and module.noise_scale == NATIVE, f"{at}: latent_unchanged_or_level")
    for d in sorted({d for d, _ in states}):
        same = [s for dd, s in states if dd == d]
        need(all(T.equal(same[0], s) for s in same[1:]), f"{at}: noise_paired depth {d}")
    need(
        all(st[k].z_H.dtype == T.float32 and st[k].z_L.dtype == T.float32 for k in st),
        f"{at}: latent_float32",
    )
    return out
