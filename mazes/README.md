# Maze experiments

From the repository root, run the CPU replay with Python and NumPy.

```sh
python -B mazes/replay.py
```

The script checks every populated field of `analysis/data/maze_hard.csv` (192 rows) and `analysis/data/maze19_summary.csv` (72 rows), including 95% intervals from 10,000 bootstrap samples. It reads saved observations and requires no network, weights or GPU. The first strictly positive score from update `m` selects the answer. If none occurs, submit the final board. Costs count updates after the edit. Accuracy gaps are in percentage points relative to fresh starts.

## Maze-Hard

The first 32 of 1,000 maps were reserved for development. Of the remaining 968, 967 allow both closures. The on-route wall blocks every original shortest path while leaving a detour. The off-route wall leaves all original shortest paths intact. The unchanged test includes all 968. Edited comparisons require a correct board at source update 16 in the same stream. Average eligible streams within each layout, then resample layouts.

`hard.npz` stores model path marks, scores and flags by run, arm, layout and update. The nine runs cover ICS-TRM and ICS-EqR seeds 0–2 with one stream per TRM and two per EqR. Arms are original, on-route kept/fresh and off-route kept/fresh. `idx` maps execution order to zero-based public rows. Paths use 900 row-major bits packed with NumPy. The replay checks connectivity and shortest length against recorded endpoints and distances, then applies the archived board-format flag. This flag requires every given cell to match and every open cell to be empty or marked as path.

To reconstruct wall choices and distances separately, supply an unchanged local copy of `sapientinc/maze-30x30-hard-1k` at revision `549754de3d67eebe57b6b22c7d226b9412d55b07`. The script verifies the file digest. The public boards are excluded.

```sh
python -B mazes/walls.py test.csv
```

Recorded inference used bfloat16, 3 high and 4 low cycles, batch size 32, EqR noise 0.01 and a 16-update cap. For batch row offset `r` and stream `i`, the base seed was `31709000 + 100000*i + 10*r`. Source initialization, source updates, matched target updates and fresh initialization used offsets 0, 1, 2 and 3.

### Optional Maze-Hard inference

Supply local copies of [ICS source](https://github.com/icsearch/ICS/tree/6ba4ad161bbba89f79fe1f70616d193c19803be1), [ICS weights](https://huggingface.co/hcshi/ICS/tree/62720724ef9cad74e22c9a338cd3339a918bfe13) and the test CSV above. The first command checks the file hashes in `pins.json` and reconstructs the inputs with Python 3.11+ and NumPy. The second runs one checkpoint and stream with CUDA PyTorch and safetensors. The recorded runs used an RTX 4090 and PyTorch 2.8.0+cu128.

```sh
python -B mazes/infer.py trm0 0 --ics ICS --weights weights/trm/maze/seed0 --csv test.csv --check-only
python -B mazes/infer.py trm0 0 --ics ICS --weights weights/trm/maze/seed0 --csv test.csv --out trm0_0.npz
```

Use `trm0` through `trm2` with stream 0 or `eqr0` through `eqr2` with stream 0 or 1 and the corresponding checkpoint directory. Each run saves its own compressed predictions and reports differences from the archive. The runner uses the archived row order and pads the final batch by repeating its last row. Numerical parity can depend on the GPU and software stack.

## Tree mazes

`maze_third.npz` contains 2,560 study-generated 30×30 maps and sparse edits. The replay solves all originals and 10,610 feasible targets by graph search. Moving the goal changes route length by −10 or +10. A door swap with goal movement changes length by +2 or −2. A door swap alone preserves the route.

`maze19_units.npz` stores exact-board, route and score-sign flags by checkpoint, edit, layout and update. Require exact boards at source updates 30–32. Keep the source state at 32 (R), start fresh (F), or use a reciprocal partner's state (U). W1 and W2 also have a second fresh stream (F2). The replay rebuilds the partner assignments and resamples each pair with both directions intact. Shortening also has a separate analysis over all eligible layouts. The primary shortening rows use pairs for W1–W2 and layouts for W3–W6. The latter correspond to P255978143, P397591202, P675253882 and P582416338 in that order. The 96-map screening counts are historical inputs.

For W1 and W2 shortening, `shortening_W*.npz` also provides grid deltas and post-edit scores. The replay decodes source predictions and verifies eligible R, F and U outcomes against the solved targets. Other comparisons use the recorded indicators. Grid tokens 1–5 represent wall, open passage, start, goal and path.

Recorded EqR inference used float32, batch size 8 and noise 0.01. These comparisons use 32 post-edit updates. For row offset `r`, source initialization used `920242247 + 4*r`. Fresh initialization and matched target updates added 1 and 3. F2 added a further 1,000,000 to both seeds.
