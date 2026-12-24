from __future__ import annotations
import hashlib
import sys
from pathlib import Path
import numpy as np


WEIGHTS = {
    ("trm", 0): (
        "trm/sudoku/seed0",
        "a967559a191a5071dc0a6d9db7e896c18d69948fc97e43f9594c8717c49f8b4f",
        "9a8e5aa51cb0d63c66c88bdc9b1e734d24c9fc1f9fdb07314c8edc29c93c416a",
    ),
    ("trm", 1): (
        "trm/sudoku/seed1",
        "9c01e95ee465c9aa74c6cb352005549ed12cd09cb886f6ea36c2f1165fac024d",
        "9a8e5aa51cb0d63c66c88bdc9b1e734d24c9fc1f9fdb07314c8edc29c93c416a",
    ),
    ("trm", 2): (
        "trm/sudoku/seed2",
        "da83ee9bc4dddc990655890d6f8d5e6ef97916af75be85ffca9aa960ed481584",
        "9a8e5aa51cb0d63c66c88bdc9b1e734d24c9fc1f9fdb07314c8edc29c93c416a",
    ),
    ("gram", 0): (
        "gram/sudoku/seed0",
        "59e406bf84d2448bb7f2ff5b127c3100a508e55520faf7e4fcb41f4e88eff532",
        "10eaadcf99e2cb627dd5959cf1f190db92c43d61b8114361576fd3cd9cf3f0f9",
    ),
    ("gram", 1): (
        "gram/sudoku/seed1",
        "1f4798a6c5d44a2d88c4b03638b2e0cba4f9089f020a5bdad76f06dff888329a",
        "10eaadcf99e2cb627dd5959cf1f190db92c43d61b8114361576fd3cd9cf3f0f9",
    ),
    ("gram", 2): (
        "gram/sudoku/seed2",
        "b69e7a45235cf45088ccc8469df8d62b42e680382dbe36477959c999f9aade9a",
        "10eaadcf99e2cb627dd5959cf1f190db92c43d61b8114361576fd3cd9cf3f0f9",
    ),
    ("eqr", 0): (
        "eqr/sudoku/seed0",
        "e278f13f8048266e6c5946f69e6fd6ee44768c71a45a17958183ca94dd6412ae",
        "d85aee660d90d0acaea461db6662ca9925c24cc94be500f84e1c31b4ec5b3c55",
    ),
    ("eqr", 1): (
        "eqr/sudoku/seed1",
        "aefa6a304184ec18f91b83947b117d0bb021df90430b94094a735728ef7ab187",
        "d85aee660d90d0acaea461db6662ca9925c24cc94be500f84e1c31b4ec5b3c55",
    ),
    ("eqr", 2): (
        "eqr/sudoku/seed2",
        "e4ba1aa981bcb3caac88a312887602ac0457db604d42171057cd2e7673adb4f4",
        "d85aee660d90d0acaea461db6662ca9925c24cc94be500f84e1c31b4ec5b3c55",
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
    "ics_baselines/gram/__init__.py": "a8b1346312b9cc3654fd9eebd26f1fd03650b39f9c56ed2caafd5f3e3c2d844e",
    "ics_baselines/gram/model.py": "d125f950f4c7827790c2af55236e1cc355425e373dccab750b30b7ab520c9eb6",
    "ics_baselines/eqr/__init__.py": "e7787eadeda34ca363d455dcd486ee3b05fc7900a0a67ac1ef4b7f71e5b58cc6",
    "ics_baselines/eqr/model.py": "f22c8faea3ce05f8b4e3ceed32200bcb8ff790cb106d0e13bd8e5cff681a979a",
}

FAMILY_ID = {"trm": 1, "gram": 2, "eqr": 3}

STAGE = {"old": 1, "cold": 2, "follow": 3, "calib": 4}

OLD, FOLLOW, BATCH = 16, 32, 64

OLD_RUN, CAPTURE_LIMIT = 32, 16


def sha(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def need(ok, msg):
    if not ok:
        raise SystemExit(f"REFUSED: {msg}")


def gen_seed(key: int, family: str, wseed: int, stream: int, batch: int, stage: str) -> int:
    ss = np.random.SeedSequence([key, FAMILY_ID[family], wseed, stream, batch, STAGE[stage]])
    return int(ss.generate_state(1, np.uint64)[0]) & (2**63 - 1)


def load_model(torch, family, wseed, dtype, ics: Path, weights: Path, device):
    for rel, want in ICS_SOURCE_SHA.items():
        need(sha(ics / rel) == want, f"ICS source differs: {rel}")
    sub, wsha, csha = WEIGHTS[(family, wseed)]
    ck = weights if (weights / "model.safetensors").is_file() else weights / sub
    need(
        sha(ck / "model.safetensors") == wsha and sha(ck / "config.json") == csha,
        f"weights differ: {sub}",
    )
    sys.path[:0] = [str(ics)]
    if family == "trm":
        from ics.trm.model import load_trm as load
    elif family == "gram":
        from ics_baselines.gram.model import load_gram as load
    else:
        from ics_baselines.eqr.model import load_eqr as load
    need(
        Path(sys.modules[load.__module__].__file__).resolve().is_relative_to(ics.resolve()),
        "Unexpected ICS import",
    )
    model = load(ck, device=device, dtype=dtype)
    need(model.inner.forward_dtype == getattr(torch, dtype), "model not in the requested dtype")
    return model, {"weights_dir": sub, "weights_sha256": wsha, "config_sha256": csha}


class Family:

    def __init__(self, torch, family, model, dev):
        self.torch, self.family, self.model, self.dev = torch, family, model, dev

    def initial(self, b, gen):
        if self.family == "eqr":
            return self.model.initial_state(b, gen)
        return self.model.initial_state(b)

    def step(self, zH, zL, x, gen):
        v = None
        if self.family == "trm":
            ids = self.torch.zeros(x.shape[0], dtype=self.torch.int32, device=x.device)
            zH, zL, logits, q = self.model.segment(zH, zL, x, ids)
        elif self.family == "gram":
            zH, zL, logits, q, v = self.model.step(zH, zL, x, gen)
        else:
            zH, zL, logits, q = self.model.step(zH, zL, x, gen)
        return zH, zL, logits, q, v


def roll(torch, fam: Family, x, depth, state, gen, keep_logits1=False):
    zH, zL = state[0].clone(), state[1].clone()
    b = x.shape[0]
    dec = np.empty((b, depth, 81), np.uint8)
    q = np.empty((b, depth), np.float32)
    v = np.empty((b, depth), np.float32) if fam.family == "gram" else None
    logits1 = None
    for t in range(depth):
        zH, zL, logits, qt, vt = fam.step(zH, zL, x, gen)
        dec[:, t] = logits.float().argmax(-1).to(torch.uint8).cpu().numpy()
        q[:, t] = qt.float().cpu().numpy()
        if v is not None:
            v[:, t] = vt.float().cpu().numpy()
        if t == 0 and keep_logits1:
            logits1 = logits.float().cpu().numpy()
    return (zH, zL), {"dec": dec, "q": q, "v": v, "logits1": logits1}


def make_gen(torch, dev, key, family, wseed, stream, batch, stage):
    if family == "trm":
        return None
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
    v = np.empty((nb, OLD_RUN), np.float32) if fam.family == "gram" else None
    H = T.zeros(nb, dtype=T.long, device=x.device)
    keep, SH, SH4 = {}, None, None
    for t in range(1, OLD_RUN + 1):
        zH, zL, logits, qt, vt = fam.step(zH, zL, x, gen)
        dec[:, t - 1] = logits.float().argmax(-1).to(T.uint8).cpu().numpy()
        q[:, t - 1] = qt.float().cpu().numpy()
        if v is not None:
            v[:, t - 1] = vt.float().cpu().numpy()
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
    return states, {"dec": dec, "q": q, "v": v, "H": H.cpu().numpy().astype(np.int16)}
