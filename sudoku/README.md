# Sudoku run replay

Run from the repository root with Python 3 and NumPy. No network, model or original puzzles are needed.

```sh
python3 -B sudoku/replay.py
python3 -B sudoku/replay.py --bootstrap --out replay-results
```

The first command checks numeric detail rows in 13 tables under `analysis/data`. The second also checks all 1,344 rows of `first_check_gaps.csv` with 4,000 paired puzzle bootstrap draws per cell. The optional `--out` directory must be new. It receives computed metrics with their keys, omitting panel labels, aggregate rows and other tasks. Absolute tolerance is 1e-8.

The main panel has 20 checkpoints × two disjoint sets of 1,200 puzzles. Of 79,200 original runs, 64,747 first approved the correct answer within 16 updates. These runs pair retained and fresh starts on the edited input. At update 16, wrong approvals number 35,054 retained and 56 fresh. The two `released_eqr_noise0.01` records enter sensitivity analyses only.

## Reading the records

Each `runs/<checkpoint>_<batch>.npz` contains numeric arrays. Original and fresh rows use the same stream-major order. Row `i` identifies puzzle slot `i % 1200` within the batch and stream `i // 1200`. Retained rows map back through the zero-based `eligible_rows` array. Replay checks this selection against the original score and correctness history.

- `original_q` spans 16 updates. `fresh_q` and `retained_q` span 32. Scores are float32, with halt minus continue for HRM. A strict positive approves. The policy submits at the first allowed approval or falls back to update 16. Later updates describe continued trajectories.
- For each start, `right`, `valid` and `unchanged` indicate an exact target match, Sudoku rule validity and equality with the preceding grid. The first unchanged bit is false. Two consecutive unchanged bits define settledness. Edited runs also have `old` (original solution), `copy` (original solution with the new clue substituted) and `match` (all edited clues satisfied).
- `same16` compares the paired edited grids. `control_q1` and `control_old1` describe the unedited continuation at update 1. Where available, `outputs_differ` records any change in cell outputs at that update.

Decode step flags in chronological order with NumPy.

```python
import numpy as np

with np.load("sudoku/runs/HRM_b1.npz", allow_pickle=False) as z:
    correct = np.unpackbits(z["retained_right"], axis=1, bitorder="little").astype(bool)
    approved = z["retained_q"] > 0
    print((approved[:, 15] & ~correct[:, 15]).sum())
```

Counts use runs. Policy accuracy, mean updates and paired intervals give each eligible puzzle equal weight, averaging streams within puzzle first.

To export a new run and check it against the recorded outcome flags and scores, run

```sh
python -B sudoku/pack.py raw/trm_seed0_b1.npz static/sudoku_single_clue.npz build/trm_seed0_b1.npz --reference sudoku/runs/trm_seed0_b1.npz
```

Omit `--reference` to export a different numerical run. Records exclude full boards, labels, cell logits and latent states.
