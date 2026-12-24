"""Replay the saved experiments and build the tables and figures offline."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    print(f"Running {script}", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", script, *args], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include resampling and auxiliary analyses")
    full = parser.parse_args().full
    run("sudoku/replay.py", *(["--bootstrap"] if full else []))
    run("mazes/replay.py")
    run("analysis/check_evidence.py")
    run("analysis/build_tables_and_figures.py")
    if full:
        run(
            "mazes/w2/table_rows.py",
            "--cases",
            "mazes/w2/endpoints512.npz",
            "--runs",
            "mazes/w2/traces",
            "--expected",
            "mazes/w2/expected_w2.json",
        )
        run("experiments/inference/check_rows.py")
        run("experiments/inference/policy_from_runs.py", "--replay")
        for cohort in ("b1", "b2"):
            run("experiments/inference/reverse_example.py", "replay", "--cohort", cohort)
        for script in ("components", "source19", "state19", "budget_audit"):
            run(f"experiments/analysis/{script}.py")
        with (ROOT / "experiments/tables/budget_audit.csv").open(newline="") as src:
            rows = list(csv.DictReader(src))
        counts = tuple(sum(float(row[k]) > 5 for row in rows) for k in ("gap", "all_EB"))
        if (len(rows), *counts) != (78, 58, 46):
            raise ValueError(f"Unexpected budget audit counts: {len(rows)}, {counts}")
    print("Replay complete.")


if __name__ == "__main__":
    main()
