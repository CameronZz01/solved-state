from __future__ import annotations
import hashlib
import sys
from pathlib import Path
import numpy as np


import types

HRM_SOURCE_SHA = {
    "models/hrm/hrm_act_v1.py": "b9c5195fc14c6f451569434905cd16849d6c56ff7723f5844604b48065ebfd39",
    "models/layers.py": "43a990635a8e9b04d9459f3715f66dd67ff53d2b0d8c354fb7c9bbde0f1cf561",
    "models/common.py": "fa749ad9b68ac0852f9cda157baa3a9c2ff8abaee973751b32b7cd010a4cf859",
    "models/sparse_embedding.py": "e827a577d2f8bc1e2e56ef0b5151a269a424fc33c8da38cfc63f6ea6f5814ec6",
}

CHECKPOINT_SHA = "0befd4a9f33a090d46df00728160ddbd69b81bcfdb8064ccfde0c867dd3836b9"

CONFIG_SHA = "b42ae8dac89e4b52f6965cc8502027ca9132d9d1ed224067e39817de8b9e1dd4"

ARCH = dict(
    H_cycles=2,
    H_layers=4,
    L_cycles=2,
    L_layers=4,
    expansion=4,
    halt_exploration_prob=0.1,
    halt_max_steps=16,
    hidden_size=512,
    num_heads=8,
    pos_encodings="rope",
    puzzle_emb_ndim=512,
)

SEQ, VOCAB, BATCH = 81, 11, 64

OLD_RUN, CAPTURE, FOLLOW = 32, 16, 32


def sha(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def need(ok, msg):
    if not ok:
        raise SystemExit(f"REFUSED: {msg}")


def sdpa_attention(q, k, v, causal=False, **_):
    import torch.nn.functional as F

    o = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal
    )
    return o.transpose(1, 2).contiguous()


def load_hrm(torch, hrm: Path, checkpoint: Path, config: Path | None, attn: str, dev: str):
    if checkpoint.is_dir():
        checkpoint = checkpoint / "checkpoint"
    if config is None:
        config = checkpoint.with_name("all_config.yaml")
    for rel, want in HRM_SOURCE_SHA.items():
        need(sha(hrm / rel) == want, f"HRM source differs: {rel}")
    need(sha(checkpoint) == CHECKPOINT_SHA, "checkpoint differs")
    need(sha(config) == CONFIG_SHA, "checkpoint config differs")
    need(attn in ("flash", "sdpa"), "attn must be flash or sdpa")
    if attn == "sdpa":
        shim = types.ModuleType("flash_attn_interface")
        shim.flash_attn_func = sdpa_attention
        sys.modules["flash_attn_interface"] = shim
    sys.path[:0] = [str(hrm)]
    import models.layers as layers
    from models.hrm.hrm_act_v1 import (
        HierarchicalReasoningModel_ACTV1,
        HierarchicalReasoningModel_ACTV1InnerCarry,
    )

    need(Path(layers.__file__).resolve() == hrm.resolve() / "models/layers.py", "Unexpected HRM import")
    bound = layers.flash_attn_func
    if attn == "sdpa":
        need(bound is sdpa_attention, "layers.py did not bind the sdpa kernel")
    else:
        need(
            getattr(bound, "__module__", "").startswith("flash_attn"),
            f"layers.py bound {bound!r}, not flash-attn",
        )
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    pre = "_orig_mod.model."
    need(all(k.startswith(pre) for k in sd), "checkpoint keys")
    sd = {k[len(pre) :]: v for k, v in sd.items()}
    n_id = int(sd["inner.puzzle_emb.weights"].shape[0])
    need(tuple(sd["inner.embed_tokens.embedding_weight"].shape) == (VOCAB, 512), "vocabulary")
    cfg = dict(ARCH, batch_size=BATCH, seq_len=SEQ, vocab_size=VOCAB, num_puzzle_identifiers=n_id)
    with torch.device(dev):
        model = HierarchicalReasoningModel_ACTV1(cfg)
    model.load_state_dict(sd, strict=True, assign=True)
    model = model.to(dev).eval()
    meta = {
        "attn": attn,
        "attn_kernel": f"{getattr(bound, '__module__', '?')}.{getattr(bound, '__name__', '?')}",
        "num_puzzle_identifiers": n_id,
        "forward_dtype": str(model.inner.forward_dtype),
        "checkpoint_sha256": CHECKPOINT_SHA,
        "config_sha256": CONFIG_SHA,
    }
    return model, HierarchicalReasoningModel_ACTV1InnerCarry, meta


class HRMStep:

    def __init__(self, torch, model, carry_cls, dev):
        self.T, self.model, self.inner, self.Carry, self.dev = torch, model, model.inner, carry_cls, dev

    def initial(self, b):
        T = self.T
        with T.device(self.dev):
            c = self.inner.empty_carry(b)
            c = self.inner.reset_carry(T.ones(b, dtype=T.bool), c)
        return c.z_H, c.z_L

    def step(self, zH, zL, x):
        ids = self.T.zeros(x.shape[0], dtype=self.T.int32, device=x.device)
        new, logits, (qh, qc) = self.inner(
            self.Carry(z_H=zH, z_L=zL), {"inputs": x, "puzzle_identifiers": ids}
        )
        return new.z_H, new.z_L, logits, qh, qc


def roll(T, m: HRMStep, x, start, depth, keep_logits1=True):
    zH, zL = start[0].clone(), start[1].clone()
    b = x.shape[0]
    dec = np.empty((b, depth, SEQ), np.uint8)
    qh = np.empty((b, depth), np.float32)
    qc = np.empty((b, depth), np.float32)
    logits1, finite = None, True
    keep = {}
    for t in range(depth):
        zH, zL, logits, h, c = m.step(zH, zL, x)
        lf = logits.float()
        finite = (
            finite
            and bool(T.isfinite(lf).all())
            and bool(T.isfinite(h).all())
            and bool(T.isfinite(c).all())
        )
        dec[:, t] = lf.argmax(-1).to(T.uint8).cpu().numpy()
        qh[:, t] = h.float().cpu().numpy()
        qc[:, t] = c.float().cpu().numpy()
        if t == 0 and keep_logits1:
            logits1 = lf.cpu().numpy()
        if t + 1 == CAPTURE:
            keep[CAPTURE] = (zH.clone(), zL.clone())
    return {"dec": dec, "qh": qh, "qc": qc, "logits1": logits1, "finite": finite, "keep": keep}


def where_rows(T, mask, new, old):
    return tuple(T.where(mask.view(-1, *([1] * (n.dim() - 1))), n, o) for n, o in zip(new, old))


def old_solve(T, m: HRMStep, x, init):
    zH, zL = init[0].clone(), init[1].clone()
    nb = x.shape[0]
    dec = np.empty((nb, OLD_RUN, SEQ), np.uint8)
    qh = np.empty((nb, OLD_RUN), np.float32)
    qc = np.empty((nb, OLD_RUN), np.float32)
    H = T.zeros(nb, dtype=T.long, device=x.device)
    SH, S16, finite = None, None, True
    for t in range(1, OLD_RUN + 1):
        zH, zL, logits, h, c = m.step(zH, zL, x)
        lf = logits.float()
        finite = (
            finite
            and bool(T.isfinite(lf).all())
            and bool(T.isfinite(h).all())
            and bool(T.isfinite(c).all())
        )
        dec[:, t - 1] = lf.argmax(-1).to(T.uint8).cpu().numpy()
        qh[:, t - 1] = h.float().cpu().numpy()
        qc[:, t - 1] = c.float().cpu().numpy()
        cur = (zH, zL)
        if SH is None:
            SH = tuple(s_.clone() for s_ in cur)
        if t <= CAPTURE:
            new = (H == 0) & (h.float().reshape(-1) > c.float().reshape(-1))
            H = T.where(new, T.full_like(H, t), H)
            SH = where_rows(T, new, cur, SH)
        if t == CAPTURE:
            S16 = tuple(s_.clone() for s_ in cur)
    SH = where_rows(T, H == 0, S16, SH)
    return {
        "dec": dec,
        "qh": qh,
        "qc": qc,
        "H": H.cpu().numpy().astype(np.int16),
        "SH": SH,
        "S16": S16,
        "finite": finite,
    }
