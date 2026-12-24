#!/bin/sh
set -eu
: "${1:?Provide the Maze-Unique dataset directory}"
python pretrain.py --config-name train/eqr_maze_unique \
  dataset.data_path="$1" ++seed=1710391657 ++wandb_mode=disabled \
  global_batch_size=768 epochs=150000 train_epochs_per_iter=5000 eval_interval_steps=5000 checkpoint_interval_steps=5000 \
  lr=0.0001 lr_min_ratio=1.0 lr_warmup_steps=2000 weight_decay=1.0 beta1=0.9 beta2=0.95 \
  puzzle_emb_lr=0.0001 puzzle_emb_weight_decay=1.0 ema=true ema_rate=0.999 \
  arch.H_cycles=3 arch.L_layers=1 arch.L_cycles=4 arch.hidden_size=128 arch.num_heads=8 \
  arch.puzzle_emb_ndim=128 arch.puzzle_emb_len=16 arch.pos_encodings=rope arch.forward_dtype=bfloat16 \
  arch.lambda_=0.95 arch.noise_scale=0.01
