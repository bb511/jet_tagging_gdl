#!/usr/bin/env bash
# ========================================================================
# VN_PAIRS EVALUATION COMMANDS
# ========================================================================
# Three eval runs, one per block of runvn_pairs_train.sh. Hand-written: the
# row has no study, so scripts/experiments/make_train_catalogues.py neither
# writes nor regenerates this file.
# Baseline only: the vector neurons embed the symmetry, so the augmentation
# and SCL regimes are not run on them.
# The rows go to results/vn_pairs/ (results_table.subdir) rather than to the
# table of the vn row in results/embedded/.
#
# Every command is commented out: copy one to run it by hand, or feed the whole
# file to scripts/experiments/submit_eval.sh, which runs them under nohup.

# ========================================================================
# vn_pairs  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# vn_pairs  nconst=16  baseline  (method=augmentation, group=none)
# best trial 155 of vn_nconst16_augmentation_none, with algorithm.pairs=true
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     data.n_folds=5 \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_pairs \
#     algorithm.num_blocks=2 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.pairs=true \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_pairs/nconst16/baseline \
#     results_table.invariance_metric=tv \
#     results_table.subdir=vn_pairs \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_pairs/nconst16/baseline

# ========================================================================
# vn_pairs  nconst=50
# ========================================================================

# ------------------------------------------------------------------------
# vn_pairs  nconst=50  baseline  (method=augmentation, group=none)
# best trial 157 of vn_nconst50_augmentation_none, with algorithm.pairs=true
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     data.n_folds=5 \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_pairs \
#     algorithm.num_blocks=3 \
#     algorithm.optimizer.lr=0.004688432069452879 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.pairs=true \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=16 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=32 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_pairs/nconst50/baseline \
#     results_table.invariance_metric=tv \
#     results_table.subdir=vn_pairs \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_pairs/nconst50/baseline

# ========================================================================
# vn_pairs  nconst=150
# ========================================================================

# ------------------------------------------------------------------------
# vn_pairs  nconst=150  baseline  (method=augmentation, group=none)
# best trial 195 of vn_nconst150_augmentation_none, with algorithm.pairs=true
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     data.n_folds=5 \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.name=vn_pairs \
#     algorithm.num_blocks=3 \
#     algorithm.optimizer.lr=0.0049250827523425545 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.pairs=true \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=32 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=32 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_pairs/nconst150/baseline \
#     results_table.invariance_metric=tv \
#     results_table.subdir=vn_pairs \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_pairs/nconst150/baseline
