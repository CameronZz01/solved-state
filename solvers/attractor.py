from __future__ import annotations
import hashlib
import sys
from pathlib import Path
import numpy as np


WEIGHTS = {
    ("attractor", 0): (
        "attractor/sudoku/seed0",
        "70535c0d8f26e35265c71c4796a4766aa135e6a6aee2996ac7bd337466075c09",
        "3e76ec0c2608885a9e26434beb947fea5342e07e432a177172dcfd2da738d2f8",
    ),
    ("attractor", 1): (
        "attractor/sudoku/seed1",
        "16fd81bd24f450e9b6a74f0c2f1c62e2e1fd1e84500d7b45fe09918fb9df644f",
        "3e76ec0c2608885a9e26434beb947fea5342e07e432a177172dcfd2da738d2f8",
    ),
    ("attractor", 2): (
        "attractor/sudoku/seed2",
        "b954f13131a2045c33412ee4b534fcf58b6566b64694971df1a0f40ec2b9c11e",
        "3e76ec0c2608885a9e26434beb947fea5342e07e432a177172dcfd2da738d2f8",
    ),
}

ICS_SOURCE_SHA = {
    "ics/__init__.py": "ddd739e25b1f22f665243bcea9ef5c2bd7445ac7652db05ea71109fad49750dd",
    "ics/data.py": "ccdb468c1269dcdfb0637335c7ce156ea8af02709aa278cdf892006f0d0793d5",
    "ics/checkpoint.py": "2f0cfb4d653571c266139394ae8465dc804f15f6d7a3d968245b87dfbe07e2e3",
    "ics/trm/__init__.py": "8fd237f1be4aeba1d2acf477a13bffefdba1f0f245ba03a758566ec6c930178a",
    "ics/trm/model.py": "92b93e103bef7d69c56eebd0ea1744c9f28458130d6e5fbc25f925efc0ba6b72",
    "ics/trm/layers.py": "3d05aacb24ae3d8583c3d7b1552fe9bd1a0917751e2161412cf7812e359c7940",
    "ics_baselines/__init__.py": "f5b305b08e398847e6100b4e22ba4fb9917a147216b2d841bfef69d541fe682a",
    "ics_baselines/attractor/__init__.py": "0d41cf6538f68994863fef8d3598c0dab688c8b94e54b161f60e74d882e1dcaa",
    "ics_baselines/attractor/model.py": "e0b09b6d2faa2271be6ccacaaa764410070fe082f5b7d8cb428f7176c29297b0",
}

RELEASED_SOLVER = {
    "H_cycles": 3,
    "deq_max_iter": 8,
    "deq_min_iter": 4,
    "deq_tol": 0.001,
    "deq_anderson_m": 5,
    "deq_anderson_beta": 1.0,
    "bptt_through": 2,
}

FAMILY, SIGMA = "attractor", 0.5

FAMILY_ID = {"attractor": 4}

STAGE = {"old": 1, "cold": 2, "follow": 3, "calib": 4}

OLD, FOLLOW, BATCH = 16, 32, 64

OLD_RUN, CAPTURE_LIMIT, SOLVER, DTYPE = 32, 16, "fixed", "bfloat16"


def sha(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def need(ok, msg):
    if not ok:
        raise SystemExit(f"REFUSED: {msg}")


def gen_seed(key: int, family: str, wseed: int, stream: int, batch: int, stage: str) -> int:
    ss = np.random.SeedSequence([key, FAMILY_ID[family], wseed, stream, batch, STAGE[stage]])
    return int(ss.generate_state(1, np.uint64)[0]) & (2**63 - 1)


def load_model(torch, wseed, solver, dtype, ics: Path, weights: Path, device):
    for rel, want in ICS_SOURCE_SHA.items():
        need(sha(ics / rel) == want, f"ICS source differs: {rel}")
    sub, wsha, csha = WEIGHTS[(FAMILY, wseed)]
    ck = weights if (weights / "model.safetensors").is_file() else weights / sub
    need(
        sha(ck / "model.safetensors") == wsha and sha(ck / "config.json") == csha,
        f"weights differ: {sub}",
    )
    sys.path[:0] = [str(ics)]
    from ics_baselines.attractor.model import load_attractor

    need(
        Path(sys.modules[load_attractor.__module__].__file__).resolve().is_relative_to(ics.resolve()),
        "Unexpected ICS import",
    )
    model = load_attractor(ck, device=device, dtype=dtype)
    need(model.inner.forward_dtype == getattr(torch, dtype), "model not in the requested dtype")
    cfg = model.config
    need(model.inner.config is cfg, "the solver reads another config object")
    need(
        {k: getattr(cfg, k) for k in RELEASED_SOLVER} == RELEASED_SOLVER,
        "the released solver settings differ",
    )
    if solver == "fixed":
        cfg.deq_min_iter = int(cfg.deq_max_iter)
    per_segment = int(cfg.H_cycles) * (int(cfg.deq_max_iter) + max(1, int(cfg.bptt_through)) + 1)
    return model, {
        "weights_dir": sub,
        "weights_sha256": wsha,
        "config_sha256": csha,
        "solver": solver,
        "solver_settings": {k: getattr(cfg, k) for k in RELEASED_SOLVER},
        "map_calls_per_segment_without_early_stop": per_segment,
    }


class Family:

    def __init__(self, torch, family, model, dev):
        self.torch, self.family, self.model, self.dev = torch, family, model, dev
        self.calls = [0]
        model.inner.L_level.register_forward_hook(self._count)

    def _count(self, *_):
        self.calls[0] += 1

    def initial(self, b, gen, stream):
        if stream == 0:
            return self.model.initial_state(b)
        n = int(self.model.config.hidden_size)
        dH = SIGMA * self.torch.randn(n, generator=gen, device=self.dev, dtype=self.torch.float32)
        dL = SIGMA * self.torch.randn(n, generator=gen, device=self.dev, dtype=self.torch.float32)
        return self.model.initial_state(b, dH, dL)

    def step(self, zH, zL, x, gen):
        ids = self.torch.zeros(x.shape[0], dtype=self.torch.int32, device=x.device)
        zH, zL, logits, q = self.model.segment(zH, zL, x, ids)
        return zH, zL, logits, q, None


def roll(torch, fam: Family, x, depth, state, gen, keep_logits1=False):
    zH, zL = state[0].clone(), state[1].clone()
    b = x.shape[0]
    dec = np.empty((b, depth, 81), np.uint8)
    q = np.empty((b, depth), np.float32)
    logits1 = None
    c0 = fam.calls[0]
    for t in range(depth):
        zH, zL, logits, qt, _ = fam.step(zH, zL, x, gen)
        dec[:, t] = logits.float().argmax(-1).to(torch.uint8).cpu().numpy()
        q[:, t] = qt.float().cpu().numpy()
        if t == 0 and keep_logits1:
            logits1 = logits.float().cpu().numpy()
    return (zH, zL), {"dec": dec, "q": q, "logits1": logits1, "calls": fam.calls[0] - c0}


def make_gen(torch, dev, key, family, wseed, stream, batch, stage):
    g = torch.Generator(device=dev)
    g.manual_seed(gen_seed(key, family, wseed, stream, batch, stage))
    return g


def where_rows(torch, mask, new, old):
    return tuple(torch.where(mask.view(-1, *([1] * (n.dim() - 1))), n, o) for n, o in zip(new, old))


def old_solve(torch, fam, x, state, gen):
    T = torch
    zH, zL = state[0].clone(), state[1].clone()
    nb = x.shape[0]
    dec = np.empty((nb, OLD_RUN, 81), np.uint8)
    q = np.empty((nb, OLD_RUN), np.float32)
    H = T.zeros(nb, dtype=T.long, device=x.device)
    keep, SH, SH4 = {}, None, None
    c0 = fam.calls[0]
    for t in range(1, OLD_RUN + 1):
        zH, zL, logits, qt, _ = fam.step(zH, zL, x, gen)
        dec[:, t - 1] = logits.float().argmax(-1).to(T.uint8).cpu().numpy()
        q[:, t - 1] = qt.float().cpu().numpy()
        cur = (zH, zL)
        if SH is None:
            SH, SH4 = tuple(s.clone() for s in cur), tuple(s.clone() for s in cur)
        if t <= CAPTURE_LIMIT:
            new = (H == 0) & (qt.float().reshape(-1) > 0)
            H = T.where(new, T.full_like(H, t), H)
            SH = where_rows(T, new, cur, SH)
        SH4 = where_rows(T, (H > 0) & (H + 4 == t), cur, SH4)
        if t in (8, 16, 32):
            keep[t] = tuple(s.clone() for s in cur)
    un = H == 0
    states = {
        "SH": where_rows(T, un, keep[16], SH),
        "SH4": where_rows(T, un, keep[16], SH4),
        "S8": keep[8],
        "S16": keep[16],
        "S32": keep[32],
    }
    return states, {
        "dec": dec,
        "q": q,
        "H": H.cpu().numpy().astype(np.int16),
        "calls": fam.calls[0] - c0,
    }
