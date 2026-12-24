# Sudoku start and edit experiments

Run from the repository root with Python 3.11+ and NumPy. These commands only read local event records and the [shared edit manifest](../../tasks/README.md).

```sh
python3 -B experiments/inference/check_rows.py
python3 -B experiments/inference/sudoku_row.py replay --cohort b1 --model eqr --seed 2
python3 -B experiments/inference/policy_from_runs.py --replay
python3 -B experiments/inference/reverse_example.py replay --cohort b1
python3 -B experiments/inference/reverse_example.py replay --cohort b2
```

- The single-edit comparison starts from the original state (R), a paired puzzle's state (U), or a fresh state (F). Both originals must be correct in a common stream at update 16, or updates 14–16 for EqR. The check rebuilds 18 rows and tests eligibility, strict positive scores and fallback at 16.
- The sixteen-edit comparison uses ICS-EqR seed 2. It checks policy totals against saved values for 444 and 435 eligible originals. Ideal timing is an upper bound that uses future correctness.
- The reverse example solves edited sources before returning to a fixed original target with ICS-TRM seed 2. The 1/16 and 1/4/16 comparisons require all listed sources to be solved. Each comparison has its own denominator.

For optional inference, use a local Sudoku-Extreme test file, ICS checkout and matching checkpoint. The runners verify file hashes in `pins.json`. Use `check` for input validation, then `run` with an unused `--out` directory for PyTorch inference. Keep decoded boards outside the repository. See each runner's `--help` for arguments.

```sh
python3 -B experiments/inference/sudoku_row.py check --cohort b1 --model trm --seed 0 \
  --source "$SOURCE" --ics "$ICS" --checkpoint "$TRM0"
```

For sixteen edits, use `forward16.py` with EqR seed 2 for both cohorts. Pass the resulting `decodes.npz` files to `policy_from_runs.py --source "$SOURCE" --b1 "$RUN1" --b2 "$RUN2" --out "$REPORT" --compare`. This also checks raw tensor hashes and compact records. Offline replay alone does not establish inference reproducibility.
