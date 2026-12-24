# External Sudoku checkpoints

Use the [reconstructed inputs](../tasks/README.md). The reference runs used Python 3.11, PyTorch 2.9.0, NumPy 2.3.5, FP32 and Apple MPS. Install PyYAML, safetensors, einops, Pydantic 2 and colorama. CPU and CUDA results can differ.

Supply a trusted checkout of [ICS](https://github.com/icsearch/ICS/tree/6ba4ad161bbba89f79fe1f70616d193c19803be1) for TRM or [EqR](https://github.com/locuslab/EqR/tree/134c7541711125860954c78463023c583b2ef21b) for EqR. Use the indicated weights repository root, preserving filenames and subdirectories.

| Model | Weights | Required files |
|---|---|---|
| GAR | [MaximeILL/GAR_ckpts](https://huggingface.co/MaximeILL/GAR_ckpts/tree/26c3f66aa6554991e8f35f1950b54cd7d84874d0) | TRM-MLP-Sudoku-Extreme.pt and .yaml |
| gaoxin | [gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp](https://huggingface.co/gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp/tree/256f32fcbe7123e8bf8c449410773a5ad311dbc5) | step_16275 and all_config.yaml |
| jgalego | [jgalego/trm-sudoku-extreme](https://huggingface.co/jgalego/trm-sudoku-extreme/tree/30156fa12589440ab3c89ac2de1472e49335a8aa) | model.safetensors and config.json |
| eqr2077, eqr2177, eqr2277 | [justadzr/eqr-sudoku-extreme-seeds](https://huggingface.co/justadzr/eqr-sudoku-extreme-seeds/tree/c966fe7124ae378824b398a7147345f0fab8c426) | SHA256SUMS and the selected seed directory |

From the repository root, run offline tests, check a checkpoint on CPU or run one cohort.

```sh
python -B -m unittest inference.test_external
python -B -m inference.external --model GAR --cohort b1 --data static --code ICS --weights GAR_ckpts --check
python -B -m inference.external --model eqr2077 --cohort b2 --data static --code EqR --weights eqr-sudoku-extreme-seeds --device mps --out raw
```

The runner saves `MODEL_COHORT.npz` with stream, puzzle and update axes. TRM uses one stream and EqR uses two with EMA weights and noise scale 0.01. Each row retains both latent states at its first positive score in 16 original updates. Scoring keeps a run only if that approval was correct. H=0 marks no approval. The edited puzzle gets 32 updates from each of the retained and fresh starts with matched random streams. The unchanged control gets one update. The 16-update comparisons use the corresponding prefix.
