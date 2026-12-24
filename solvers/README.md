# Sudoku inference

Build the two [input cohorts](../tasks) under `static/`. Supply the trusted upstream code and weights locally. Use PyTorch with NumPy, safetensors, Pydantic 2, einops, colorama and OmegaConf. The CUDA HRM run uses flash-attn 2.8.3. The [weight manifest](../configs/checkpoints.csv) lists the required files.

| Family | Source | Weights |
|---|---|---|
| trm, gram, eqr, attractor | [ICS](https://github.com/icsearch/ICS/tree/6ba4ad161bbba89f79fe1f70616d193c19803be1) | [hcshi/ICS](https://huggingface.co/hcshi/ICS) |
| released | [EqR](https://github.com/locuslab/EqR/tree/134c7541711125860954c78463023c583b2ef21b) | [locuslab/EqR-model](https://huggingface.co/locuslab/EqR-model) |
| hrm | [HRM](https://github.com/sapientinc/HRM/tree/ac15626f8db096a63c775b84c9dc868776a6feda) | [HRM-checkpoint-sudoku-extreme](https://huggingface.co/sapientinc/HRM-checkpoint-sudoku-extreme) |

From the repository root, verify a load on CPU or run a cohort on CUDA.

```sh
python -B -m solvers.run --family trm --seed 0 --cohort b1 --code ICS --weights ICS-weights --check
python -B -m solvers.run --family eqr --seed 1 --cohort b2 --code ICS --weights ICS-weights
python -B -m solvers.run --family released --noise 0.01 --cohort b1 --code EqR --weights EqR-model
python -B -m solvers.run --family hrm --cohort b1 --code HRM --weights HRM-checkpoint-sudoku-extreme
```

Use seeds 0–2 for ICS. Run both cohorts separately. Released EqR uses noise 0.5 in the main panel and 0.01 for sensitivity. The original checkpoint configuration and inference overrides are separate. Attractor fixes the low-level iteration count at eight.

Raw outputs go to `raw/`. After all initial and [external](../inference) runs, regenerate the score sweeps in a separate directory.

```sh
mkdir -p build/sweeps
python -B analysis/first_check_sweep.py . configs/sources.csv raw build/sweeps
python -B analysis/copied_clue_at_16.py . configs/sources.csv raw build/sweeps/copied_clue_at_16.csv
python -B analysis/old_grid_at_every_update.py . configs/sources.csv raw build/sweeps/old_grid_at_every_update.csv
```
