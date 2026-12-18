#!/usr/bin/env bash
# ========================================================================
# FLOAT32 EVALUATION COMMANDS
# ========================================================================
# Twelve eval runs, in full float32 (extras.matmul_precision=highest), of the
# main checkpoints of lgatr_slim, lgatr_slim_lorentz, lorentznet and
# pelican_lorentz at 16, 50 and 150 constituents, which were trained and first
# evaluated with TF32 matrix products: they measure what each row's accuracy
# and invariance owe to TF32's rounding. Blocks 1 to 3 hold lgatr_slim at 16,
# 50 and 150, 4 to 6 lgatr_slim_lorentz, 7 to 9 lorentznet and 10 to 12
# pelican_lorentz. Each block repeats the algorithm overrides of its block of
# run<row>_eval.sh, reads the main run's manifest alone, and writes its row,
# <row>_fp32 (algorithm.name), to results/embedded_fp32/ rather than beside
# the TF32 rows of results/embedded/. Blocks are labelled
# <row>_nconst<N>_baseline: select one with --only by that label or by its
# index.
# Hand-written: scripts/experiments/make_train_catalogues.py neither writes
# nor regenerates this file.
#
# Every command is commented out: copy one to run it by hand, or feed the whole
# file to scripts/experiments/submit_eval.sh, which runs them under nohup.

# ========================================================================
# lgatr_slim  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# lgatr_slim  nconst=16  baseline  (method=augmentation, group=none)  fp32
# best trial 196 of lgatr_slim_nconst16_augmentation_none, val/acc_best=0.730916
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lgatr_slim_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.hidden_s_channels=64 \
#     algorithm.hidden_v_channels=32 \
#     algorithm.mlp_ratio=2 \
#     algorithm.name=lgatr_slim_fp32 \
#     algorithm.num_blocks=12 \
#     algorithm.num_heads=8 \
#     algorithm.optimizer.lr=0.0005319961902662282 \
#     algorithm.optimizer.weight_decay=0.01 \
#     checkpoint_manifest_path=logs/train/hls4ml/lgatr_slim/nconst16/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lgatr_slim/nconst16/baseline_fp32

# ========================================================================
# lgatr_slim  nconst=50
# ========================================================================

# ------------------------------------------------------------------------
# lgatr_slim  nconst=50  baseline  (method=augmentation, group=none)  fp32
# best trial 74 of lgatr_slim_nconst50_augmentation_none, val/acc_best=0.837432
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lgatr_slim_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.1 \
#     algorithm.hidden_s_channels=96 \
#     algorithm.hidden_v_channels=32 \
#     algorithm.mlp_ratio=4 \
#     algorithm.name=lgatr_slim_fp32 \
#     algorithm.num_blocks=12 \
#     algorithm.num_heads=4 \
#     algorithm.optimizer.lr=0.0013838018595506154 \
#     algorithm.optimizer.weight_decay=0.01 \
#     checkpoint_manifest_path=logs/train/hls4ml/lgatr_slim/nconst50/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lgatr_slim/nconst50/baseline_fp32

# ========================================================================
# lgatr_slim  nconst=150
# ========================================================================

# ------------------------------------------------------------------------
# lgatr_slim  nconst=150  baseline  (method=augmentation, group=none)  fp32
# best trial 182 of lgatr_slim_nconst150_augmentation_none, val/acc_best=0.843879
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lgatr_slim_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.1 \
#     algorithm.hidden_s_channels=64 \
#     algorithm.hidden_v_channels=16 \
#     algorithm.mlp_ratio=2 \
#     algorithm.name=lgatr_slim_fp32 \
#     algorithm.num_blocks=12 \
#     algorithm.num_heads=8 \
#     algorithm.optimizer.lr=0.0021133664084203494 \
#     algorithm.optimizer.weight_decay=0.01 \
#     checkpoint_manifest_path=logs/train/hls4ml/lgatr_slim/nconst150/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lgatr_slim/nconst150/baseline_fp32

# ========================================================================
# lgatr_slim_lorentz  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# lgatr_slim_lorentz  nconst=16  baseline  (method=augmentation, group=none)  fp32
# best trial 168 of lgatr_slim_lorentz_nconst16_augmentation_none, val/acc_best=0.687154
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lgatr_slim_lorentz_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.1 \
#     algorithm.hidden_s_channels=32 \
#     algorithm.hidden_v_channels=32 \
#     algorithm.mlp_ratio=2 \
#     algorithm.name=lgatr_slim_lorentz_fp32 \
#     algorithm.num_blocks=12 \
#     algorithm.num_heads=8 \
#     algorithm.optimizer.lr=0.004397679258182307 \
#     algorithm.optimizer.weight_decay=0.0 \
#     checkpoint_manifest_path=logs/train/hls4ml/lgatr_slim_lorentz/nconst16/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lgatr_slim_lorentz/nconst16/baseline_fp32

# ========================================================================
# lgatr_slim_lorentz  nconst=50
# ========================================================================

# ------------------------------------------------------------------------
# lgatr_slim_lorentz  nconst=50  baseline  (method=augmentation, group=none)  fp32
# best trial 167 of lgatr_slim_lorentz_nconst50_augmentation_none, val/acc_best=0.814658
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lgatr_slim_lorentz_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.hidden_s_channels=96 \
#     algorithm.hidden_v_channels=32 \
#     algorithm.mlp_ratio=2 \
#     algorithm.name=lgatr_slim_lorentz_fp32 \
#     algorithm.num_blocks=12 \
#     algorithm.num_heads=8 \
#     algorithm.optimizer.lr=0.0013607618089358372 \
#     algorithm.optimizer.weight_decay=0.05 \
#     checkpoint_manifest_path=logs/train/hls4ml/lgatr_slim_lorentz/nconst50/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lgatr_slim_lorentz/nconst50/baseline_fp32

# ========================================================================
# lgatr_slim_lorentz  nconst=150
# ========================================================================

# ------------------------------------------------------------------------
# lgatr_slim_lorentz  nconst=150  baseline  (method=augmentation, group=none)  fp32
# best trial 127 of lgatr_slim_lorentz_nconst150_augmentation_none, val/acc_best=0.826551
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lgatr_slim_lorentz_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.hidden_s_channels=64 \
#     algorithm.hidden_v_channels=32 \
#     algorithm.mlp_ratio=4 \
#     algorithm.name=lgatr_slim_lorentz_fp32 \
#     algorithm.num_blocks=12 \
#     algorithm.num_heads=4 \
#     algorithm.optimizer.lr=0.0002599157572021059 \
#     algorithm.optimizer.weight_decay=0.01 \
#     checkpoint_manifest_path=logs/train/hls4ml/lgatr_slim_lorentz/nconst150/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lgatr_slim_lorentz/nconst150/baseline_fp32

# ========================================================================
# lorentznet  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# lorentznet  nconst=16  baseline  (method=augmentation, group=none)  fp32
# best trial 170 of lorentznet_nconst16_augmentation_none, val/acc_best=0.660080
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lorentznet_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.c_weight=0.3125694315437945 \
#     algorithm.dropout=0.0 \
#     algorithm.n_hidden=72 \
#     algorithm.n_layers=6 \
#     algorithm.name=lorentznet_fp32 \
#     algorithm.optimizer.lr=0.0018759351863429335 \
#     algorithm.optimizer.weight_decay=1e-07 \
#     checkpoint_manifest_path=logs/train/hls4ml/lorentznet/nconst16/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lorentznet/nconst16/baseline_fp32

# ========================================================================
# lorentznet  nconst=50
# ========================================================================

# ------------------------------------------------------------------------
# lorentznet  nconst=50  baseline  (method=augmentation, group=none)  fp32
# best trial 68 of lorentznet_nconst50_augmentation_none, val/acc_best=0.791322
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lorentznet_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.c_weight=0.0027709064824151504 \
#     algorithm.dropout=0.1 \
#     algorithm.n_hidden=72 \
#     algorithm.n_layers=6 \
#     algorithm.name=lorentznet_fp32 \
#     algorithm.optimizer.lr=0.0016106992417331738 \
#     algorithm.optimizer.weight_decay=0.0 \
#     checkpoint_manifest_path=logs/train/hls4ml/lorentznet/nconst50/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lorentznet/nconst50/baseline_fp32

# ========================================================================
# lorentznet  nconst=150
# ========================================================================

# ------------------------------------------------------------------------
# lorentznet  nconst=150  baseline  (method=augmentation, group=none)  fp32
# best trial 39 of lorentznet_nconst150_augmentation_none, val/acc_best=0.799047
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/lorentznet_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.c_weight=0.0001011765309617452 \
#     algorithm.dropout=0.1 \
#     algorithm.n_hidden=72 \
#     algorithm.n_layers=6 \
#     algorithm.name=lorentznet_fp32 \
#     algorithm.optimizer.lr=0.0012538415205578719 \
#     algorithm.optimizer.weight_decay=0.0 \
#     checkpoint_manifest_path=logs/train/hls4ml/lorentznet/nconst150/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/lorentznet/nconst150/baseline_fp32

# ========================================================================
# pelican_lorentz  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# pelican_lorentz  nconst=16  baseline  (method=augmentation, group=none)  fp32
# best trial 111 of pelican_lorentz_nconst16_augmentation_none, val/acc_best=0.660002
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/pelican_lorentz_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.n_blocks=5 \
#     algorithm.n_hidden=25 \
#     algorithm.n_message=35 \
#     algorithm.name=pelican_lorentz_fp32 \
#     algorithm.optimizer.lr=0.0035038960298257225 \
#     algorithm.optimizer.weight_decay=0.005 \
#     checkpoint_manifest_path=logs/train/hls4ml/pelican_lorentz/nconst16/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/pelican_lorentz/nconst16/baseline_fp32

# ========================================================================
# pelican_lorentz  nconst=50
# ========================================================================

# ------------------------------------------------------------------------
# pelican_lorentz  nconst=50  baseline  (method=augmentation, group=none)  fp32
# best trial 163 of pelican_lorentz_nconst50_augmentation_none, val/acc_best=0.793824
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/pelican_lorentz_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.025 \
#     algorithm.n_blocks=5 \
#     algorithm.n_hidden=35 \
#     algorithm.n_message=35 \
#     algorithm.name=pelican_lorentz_fp32 \
#     algorithm.optimizer.lr=0.0025294648648246003 \
#     algorithm.optimizer.weight_decay=0.005 \
#     checkpoint_manifest_path=logs/train/hls4ml/pelican_lorentz/nconst50/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/pelican_lorentz/nconst50/baseline_fp32

# ========================================================================
# pelican_lorentz  nconst=150
# ========================================================================

# ------------------------------------------------------------------------
# pelican_lorentz  nconst=150  baseline  (method=augmentation, group=none)  fp32
# hyperparameters of the experiment config (no study)
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/pelican_lorentz_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.name=pelican_lorentz_fp32 \
#     checkpoint_manifest_path=logs/train/hls4ml/pelican_lorentz/nconst150/baseline/checkpoint_manifest.json \
#     extras.matmul_precision=highest \
#     results_table.invariance_metric=tv \
#     results_table.subdir=embedded_fp32 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/pelican_lorentz/nconst150/baseline_fp32
