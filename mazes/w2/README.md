# W2

This study trained W2 on [Maze-Unique](https://huggingface.co/datasets/locuslab/EqR-data/tree/bcb7d45c157c06a054b715933557d266f5bd9d7f) with [EqR](https://github.com/locuslab/EqR/tree/134c7541711125860954c78463023c583b2ef21b). The portable checkpoint contains model and EMA tensors at step 135,000 of 150,000. See [training settings and tensor digests](eqr-portable-receipt.json).

From this directory, verify the archived 512-layout endpoint panel.

```sh
python -B table_rows.py --cases endpoints512.npz --runs traces --expected expected_w2.json
```

To regenerate traces on Apple MPS, install the local requirements and supply the pinned EqR checkout.

```sh
python -B load_w2.py --repo /path/to/EqR
python -B replay_endpoints.py --repo /path/to/EqR --bundle . --cases endpoints512.npz --out runs
python -B table_rows.py --cases endpoints512.npz --runs runs --expected expected_w2.json
```

To retrain, run `sh /path/to/mazes/w2/train.sh /path/to/maze-30x30-unique-1k` from the pinned EqR checkout.
