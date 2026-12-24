# Sudoku cohorts

Use Python 3.11+, NumPy and a local copy of [Sudoku-Extreme test.csv](https://huggingface.co/datasets/sapientinc/sudoku-extreme/blob/58942f96baeb572ca3127e2a9e9c70f330783d6b/test.csv). From the repository root, run either command with a fresh output directory.

```sh
python -B tasks/sudoku.py --source test.csv --single --out static
python -B tasks/sudoku.py --source test.csv --solve --out static-full
```

Both modes rebuild two disjoint sets of 1,200 source puzzles and their single-clue edits. The solver checks uniqueness without reading the answer column. The files are `sudoku_single_clue.npz` and `sudoku_single_clue_b2.npz`. Full mode adds `graded_chains.npz`, `graded_chains_b2.npz` and `swap_partners.npz`. Original-order NPY inputs also work with blank 1 and digits 2–10, or use `--encoding digits` for 0–9.

In `sudoku_edits.csv`, source rows exclude the header and all indices start at zero. Each edit replaces a given at a row-major cell with the indicated digit. All prefixes preserve the blank mask. Use `steps_reached` to exclude unreachable entries. Swap and donor indices refer to cohort positions. Missing swap partners have index −1 in the CSV and self-indices in the archive. The 587 and 592 pairs precede eligibility filtering. `search_counts.npz` preserves search counts and stratum IDs for archive reconstruction. It contains no boards or answers.
