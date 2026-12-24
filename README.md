# Solved State

Experiments on learned stopping in recursive solvers. The central comparison changes one Sudoku clue after a correct solution and evaluates retained and fresh states on the same edited puzzle.

## Offline reproduction

Use Python 3.11 or later. All replay data are included.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py --full
```

Omit `--full` for the main replay. Generated tables and figures go to `build/`. Auxiliary analyses write to `experiments/tables/`. No model downloads or GPU are needed.

| Directory | Contents |
|---|---|
| [analysis](analysis/data) | Numerical snapshots and scripts for 27 tables and five figures |
| [sudoku](sudoku) | Per-update scores and outcome flags for 20 checkpoints on two cohorts, plus a noise sensitivity check |
| [tasks](tasks) | Edit recipes and reconstruction of both 1,200-puzzle cohorts |
| [solvers](solvers) and [inference](inference) | Single-clue runners for the initial 14 checkpoints and six external checkpoints |
| [experiments](experiments/inference) | State swaps, capture depth, component interventions, graded edits and timing bounds |
| [mazes](mazes) | Maze-Hard and tree-maze tasks, traces and replay |
| [configs](configs) | Protocol, architecture settings and checkpoint digests |

The replay verifies saved outcomes and regenerates summaries. Fresh inference requires the upstream datasets, code and weights linked in each directory. Only the study-trained [W2 checkpoint](mazes/w2) is bundled. Device and precision changes can affect individual trajectories.
