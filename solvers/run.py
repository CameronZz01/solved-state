"""Single-clue inference with the original Sudoku checkpoint adapters."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import attractor, hrm, ics, released

COHORTS = {
    "b1": (
        "sudoku_single_clue.npz",
        "9fbda911018aad8b23697c609af2c042d6bc90fdde578f06bea2e28e94f2c8aa",
        20261208,
        (2026120511, 2026120512),
    ),
    "b2": (
        "sudoku_single_clue_b2.npz",
        "b61f9a8a425bc9d444c200b55063746ec7499a2c26ca1318bfd784f7f4016bc9",
        20261214,
        (2026121411, 2026121412),
    ),
}


def read_data(folder, cohort):
    name, expected, *_ = COHORTS[cohort]
    path = folder / name
    with np.load(path, allow_pickle=False) as d:
        rows, old, new = d["rows"], d["inputs_old"], d["inputs_new"]
    if old.shape != new.shape or old.shape != (1200, 81) or rows.shape != (1200,):
        raise ValueError(f"Unexpected cohort dimensions for {name}")
    if hashlib.sha256(rows.tobytes() + old.tobytes() + new.tobytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected input digest for {name}")
    return rows, old, new


def run_ics(torch, solver, device, key, seed, stream, index, xo, xn):
    attr = solver.family == "attractor"
    lib = attractor if attr else ics

    def rng(stage):
        return lib.make_gen(torch, device, key, solver.family, seed, stream, index, stage)

    def initial(g):
        if attr:
            return solver.initial(len(xo), g, stream)
        return solver.initial(len(xo), g)

    old = torch.as_tensor(xo, dtype=torch.int32, device=device)
    new = torch.as_tensor(xn, dtype=torch.int32, device=device)
    g = rng("old")
    states, origin = lib.old_solve(torch, solver, old, initial(g), g)
    out = {"old": origin["dec"], "old_q": origin["q"], "H": origin["H"]}
    if origin.get("v") is not None:
        out["old_v"] = origin["v"]
    fresh = initial(rng("cold"))
    end_states = {}
    for name, x, state, n in (
        ("R_H", new, states["SH"], 32),
        ("F", new, fresh, 32),
        ("C_H", old, states["SH"], 4),
    ):
        generator = rng("follow")
        _, r = lib.roll(torch, solver, x, n, state, generator, keep_logits1=name != "F")
        if generator is not None:
            after = generator.get_state()
            if n in end_states and not torch.equal(after, end_states[n]):
                raise ValueError("Unmatched random streams for equal-length branches")
            end_states[n] = after
        out[name], out[name + "_q"] = r["dec"], r["q"]
        if name != "F":
            out["logits1_" + name] = r["logits1"]
        if r.get("v") is not None:
            out[name + "_v"] = r["v"]
    return out


def run_hrm(torch, solver, dev, xo, xn):
    old = torch.as_tensor(xo, dtype=torch.int32, device=dev)
    new = torch.as_tensor(xn, dtype=torch.int32, device=dev)
    init = solver.initial(len(xo))
    r = hrm.old_solve(torch, solver, old, init)
    out = {"old": r["dec"], "old_qh": r["qh"], "old_qc": r["qc"], "H": r["H"]}
    hrm.need(r["finite"], "nonfinite HRM output")
    for name, x, state in (("R_H", new, r["SH"]), ("F", new, init), ("C_H", old, r["SH"])):
        r = hrm.roll(torch, solver, x, state, hrm.FOLLOW)
        hrm.need(r["finite"], "nonfinite HRM output")
        out[name], out[name + "_qh"], out[name + "_qc"] = r["dec"], r["qh"], r["qc"]
        out["logits1_" + name] = r["logits1"]
    return out


def load(torch, a, dev):
    if a.family == "hrm":
        net, carry, _ = hrm.load_hrm(torch, a.code, a.weights, a.config, a.attn, a.device)
        return hrm.HRMStep(torch, net, carry, dev)
    if a.family == "released":
        released.NATIVE = a.noise
        net, _ = released.eqr_model(torch, a.code, a.weights)
        return net.to(dev)
    if a.family == "attractor":
        net, _ = attractor.load_model(torch, a.seed, "fixed", "bfloat16", a.code, a.weights, a.device)
        return attractor.Family(torch, a.family, net, dev)
    dtype = "float32" if a.family == "trm" else "bfloat16"
    net, _ = ics.load_model(torch, a.family, a.seed, dtype, a.code, a.weights, a.device)
    return ics.Family(torch, a.family, net, dev)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--family", choices=("trm", "gram", "eqr", "attractor", "hrm", "released"), required=True
    )
    p.add_argument("--seed", type=int, choices=(0, 1, 2))
    p.add_argument("--cohort", choices=COHORTS, required=True)
    p.add_argument(
        "--weights", type=Path, required=True, help="Upstream weights repository or checkpoint directory"
    )
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--noise", type=float, choices=(0.5, 0.01))
    p.add_argument(
        "--attn",
        choices=("flash", "sdpa"),
        help="HRM kernel. Defaults to FlashAttention for CUDA and SDPA for CPU",
    )
    p.add_argument("--data", type=Path, default=Path("static"))
    p.add_argument("--out", type=Path, default=Path("raw"))
    p.add_argument(
        "--device", choices=("cpu", "cuda"), help="Defaults to CUDA for runs and CPU for --check"
    )
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.device is None:
        a.device = "cpu" if a.check else "cuda"
    if a.attn is None:
        a.attn = "sdpa" if a.device == "cpu" else "flash"
    if a.family != "released" and a.noise is not None:
        p.error("--noise is only for the released EqR")
    if a.family == "released":
        a.noise = 0.5 if a.noise is None else a.noise
    if (a.family in ("hrm", "released")) != (a.seed is None):
        p.error("Specify a seed only for ICS checkpoints")
    name = {"hrm": "HRM", "released": f"released_eqr_noise{a.noise}"}.get(
        a.family, f"{a.family}_seed{a.seed}"
    )
    path = a.out / f"{name}_{a.cohort}.npz"
    if path.exists() and not a.check:
        p.error(f"Refusing to overwrite {path}")
    rows, xo, xn = read_data(a.data, a.cohort)
    _, _, key, seeds = COHORTS[a.cohort]
    import torch

    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        model = load(torch, a, dev)
        if a.check:
            print("Verified", name, a.cohort, len(rows), "rows")
            return
        runs = []
        for stream in range(1 if a.family in ("trm", "hrm") else 2):
            parts = []
            for b, o in enumerate(range(0, len(rows), 64)):
                old, new = xo[o : o + 64], xn[o : o + 64]
                if a.family == "hrm":
                    batch = run_hrm(torch, model, dev, old, new)
                elif a.family == "released":
                    batch = released.depth_batch(
                        torch, model, dev, old, new, released.batch_seed(seeds[stream], b), f"batch {b}"
                    )
                else:
                    batch = run_ics(torch, model, dev, key, a.seed, stream, b, old, new)
                parts.append(batch)
            runs.append({k: np.concatenate([r[k] for r in parts]) for k in parts[0]})
    out = runs[0] if a.family == "hrm" else {k: np.stack([r[k] for r in runs]) for k in runs[0]}
    a.out.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(f, rows=rows, **out)
    print(path)


if __name__ == "__main__":
    main()
