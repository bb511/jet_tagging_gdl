#!/usr/bin/env bash
# ========================================================================
# VN_HGQ TRAINING COMMANDS
# ========================================================================
# The quantisation-aware trainings of the vector neurons (vn_hgq) at 16, 50 and
# 150 constituents and the float networks (vn) they start from, in the baseline
# regime alone: the vector neurons embed the symmetry. Hand-written: vn_hgq has
# no study, so scripts/experiments/make_train_catalogues.py neither writes nor
# regenerates this file.
# The FPGA comparison with JEDI-linear rests on blocks 48 to 53 and the float
# runs they start from, blocks 16, 22 and 29 to 32; the latency ablation rests
# on blocks 5, 10 to 13 and 15 and their float runs, blocks 1, 6 to 9 and 14.
# The other blocks record earlier designs.
# A fine-tune names its float run in algorithm.init_from and starts once that
# run has finished. The blocks of one row and constituent count share a label,
# so select them with --only <index>, never by name.
# The blocks behind the paper's fold figures were also fitted on five folds
# (submit_train.sh --folds 5). Fold i of a fine-tune starts from fold i of its
# float run, named by the checkpoint its manifest records
# (algorithm.init_from=<float run>/fold_<i>/checkpoints/epoch_<k>.ckpt): a run
# directory as init_from is read for its main run alone.
#
# Block 1 trains the float reference, the vn study's best at 16 constituents
# with one block in place of two, at about half the depth and cost
# (baseline_1block). Blocks 2 to 5 fine-tune it at one constant beta each, the
# last epoch being the model; the grid 1e-08 to 3e-07 takes the initial EBOPs
# term from a few per cent of the initial cross-entropy to about its size.
# The latency ablation switches off, one after another, the channel gate
# (algorithm.gate=false), the head's 64-wide hidden layer (head_layers [32]),
# the second layer of the scalar MLP (algorithm.mlp_layers=1), the
# per-constituent stream (algorithm.stream_channels=0) and the tensor invariants
# (algorithm.tensor_invariants=0). Blocks 6 to 9 and 14 train these float
# variants of the reference (baseline_1block_<tag>), and blocks 10 to 13 and 15
# fine-tune each at beta=3e-07.
# Blocks 16 and 17 train two float variants without the gate, with head [32],
# the two-layer scalar MLP and no stream, at the reference's widths and at those
# of the vn study's best one-block trial (_wide). Blocks 18 to 20 fine-tune the
# no-stream variant of block 9 and these two at beta=3e-07 with the batch
# normalisations folded into the dense layers that follow them
# (algorithm.quantisation.fold_norm=true) and truncating data lanes
# (algorithm.quantisation.round_mode=TRN), which take the normalisations'
# constant multiplies and the half-LSB rounding adders out of the design
# (foldtrn). Block 19 is the design without the axis offset at 16 constituents.
# Blocks 21 and 22 train two designs of the one-block search with the leader's
# offset from the full jet's axis (data.full_axis=true,
# algorithm.axis_offset=true; vn_cheap_axis_optuna.yaml): A1, the search's best
# (head [64,32], 128 scalar channels), and A2, its best with head [32]
# (baseline_1block_axis_<tag>). Blocks 23 and 24 fine-tune them as blocks 18 to
# 20 do.
# Blocks 25 to 28 fine-tune the designs of blocks 19 and 24 at other betas, and
# that of block 19 from a third of its learning rate (lr3e-04), to see what the
# accuracy lost in the first epoch of the fine-tune costs.
# Blocks 29 to 32 train the designs at 50 and 150 constituents, each the best
# trial of the one-block search at that count with head [32] and 32 scalar
# channels, the latency class of block 19: without the offset
# (vn_cheap_optuna.yaml, tag cheap_h32) and with it (vn_cheap_axis_optuna.yaml,
# tag cheap_axis_h32). Blocks 33 to 36 fine-tune them as blocks 18 to 20 do.
# Blocks 37 and 38 train the designs of blocks 19 and 24 from the same float
# runs with the recipe of the published JEDI-linear (arXiv:2508.15468;
# configs/sweep-n16-f3.yaml and src/train.py of its code): 7000 epochs at
# batches of 2790, Adam without weight decay or clipping, a cosine from 3e-3 to
# 1e-6 over nine tenths of each 100 epochs and flat for the rest
# (CosineRestarts), and beta ramped linearly from 2e-08 to 3e-07 over 2000
# epochs, then logarithmically to 3e-06 at the last (jedirecipe). A checkpoint
# is kept every 50 epochs, since a design is picked from the front of the
# calibrated evaluations, not at the last epoch.
# Block 39 trains the two-block vn of runvn_train.sh at 16 in float with the
# leader's offset from the full jet's axis (baseline_axis). With the float
# JEDI-linear on that axis (row jedi_linear_axis, block 9 of
# runjedi_linear_hgq_train.sh), it separates the full axis, on which the
# published JEDI-linear's inputs are measured, from its 7000-epoch recipe.
# Blocks 40 and 41 repeat blocks 37 and 38 with a checkpoint every epoch, as
# HGQ2's ParetoFront keeps them in the published code (everyepoch), and blocks
# 42 and 43 repeat blocks 40 and 41 with the input words trained by HGQ2
# (algorithm.quantisation.trained_words), one width per slot from the trigger's
# (trainedwords). Blocks 44 to 47 do the same at 50 and 150 constituents for the
# designs of blocks 33 to 36: without the offset on the trigger's fixed words
# (44, 46) and with it on trained words (45, 47).
# Blocks 48 to 53, the designs of the comparison, repeat blocks 40, 43 and 44 to
# 47 at a peak learning rate of 1e-3 (lr1e-3) in place of the recipe's 3e-3,
# under which they collapse before reaching JEDI-linear's operating EBOPs.
#
# Every command is commented out: copy one to run it by hand, or feed the whole
# file to scripts/experiments/submit_train.sh, which runs them under nohup.

# ========================================================================
# vn  nconst=16  (the float reference)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block: the float reference the quantised blocks
# start from
# hand-written: the study's best at nconst=16 with num_blocks=1
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block

# ========================================================================
# vn_hgq  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-08
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=1e-08 \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta1e-08

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-08
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-08 \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta3e-08

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-07
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=1e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta1e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta3e-07

# ========================================================================
# latency ablation of the one-block network  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate:
# no channel gate
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32:
# no gate, head [32]
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_mlp1:
# no gate, head [32], one-layer scalar MLP
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_mlp1_nostream:
# no gate, head [32], one-layer scalar MLP, no stream
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate:
# no channel gate
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32:
# no gate, head [32]
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32 \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1:
# no gate, head [32], one-layer scalar MLP
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1 \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1_nostream:
# no gate, head [32], one-layer scalar MLP, no stream
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_beta3e-07

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_mlp1_nostream_notensor:
# no gate, head [32], one-layer scalar MLP, no stream, no tensor invariants
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=0 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream_notensor

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1_nostream_notensor:
# no gate, head [32], one-layer scalar MLP, no stream, no tensor invariants
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream_notensor \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=0 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_notensor_beta3e-07

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_nostream:
# no gate, head [32], no stream, the two-layer scalar MLP kept
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_nostream_wide:
# no gate, head [32], no stream, at the widths of the vn study's best
# one-block trial (8 vector channels, 64 scalar channels, 32 forms, 2 tensors)
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=64 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=8 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream_wide

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1_nostream_foldtrn:
# no gate, head [32], one-layer scalar MLP, no stream, folded
# normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_nostream_foldtrn:
# no gate, head [32], no stream, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_nostream_wide_foldtrn:
# no gate, head [32], no stream, the one-block search's widths, folded
# normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream_wide \
#     algorithm.invariants=32 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=64 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=8 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_wide_foldtrn_beta3e-07

# ========================================================================
# vn and vn_hgq  nconst=16  (the full-axis offset, A1 and A2)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, full-axis offset axis_a1:
# no gate, no stream, head [64,32], 128 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: trial 134 of vn_cheap_axis_nconst16_augmentation_none
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.007221469209238472 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a1

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, full-axis offset axis_a2:
# no gate, no stream, head [32], 128 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: the best head-[32] trial of vn_cheap_axis_nconst16_augmentation_none
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.008220876046413613 \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# full-axis offset axis_a1_foldtrn:
# the design of block 21, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a1 \
#     algorithm.invariants=8 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a1_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# full-axis offset axis_a2_foldtrn:
# the design of block 22, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_beta3e-07

# ========================================================================
# vn_hgq  nconst=16  (the beta scan and the learning-rate check of blocks 19 and 24)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-07
# the design without the axis offset (block 19) at beta=1e-07: no gate, head [32], no stream, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=1e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta1e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-08
# the design without the axis offset (block 19) at beta=3e-08
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-08 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta3e-08

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-07
# A2 (block 24) at beta=1e-07: the full-axis offset design, folded
# normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta=1e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_beta1e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# the design without the axis offset (block 19) at beta=3e-07, the fine-tune starting at a third of the learning rate
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler.initial_learning_rate=3.0e-4 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_lr3e-04_beta3e-07

# ========================================================================
# vn  nconst=50 and 150  (the one-block search's head-[32] designs, without and with the offset)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=50 baseline, one block, cheap_h32:
# no gate, no stream, head [32], 32 scalar channels
# hand-written: trial 123 of vn_cheap_nconst50_augmentation_none
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.008837575109767657 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_h32

# ------------------------------------------------------------------------
# vn nconst=50 baseline, one block, cheap_axis_h32:
# no gate, no stream, head [32], 32 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: trial 130 of vn_cheap_axis_nconst50_augmentation_none
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.00599615570775775 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32

# ------------------------------------------------------------------------
# vn nconst=150 baseline, one block, cheap_h32:
# no gate, no stream, head [32], 32 scalar channels
# hand-written: trial 153 of vn_cheap_nconst150_augmentation_none
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.009926512074188387 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_h32

# ------------------------------------------------------------------------
# vn nconst=150 baseline, one block, cheap_axis_h32:
# no gate, no stream, head [32], 32 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: trial 162 of vn_cheap_axis_nconst150_augmentation_none
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.006499577920199478 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32

# ========================================================================
# vn_hgq  nconst=50 and 150  (their fine-tunes at beta=3e-07, folded normalisations, truncating data lanes)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_h32_foldtrn: the design of block 29, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_h32 \
#     algorithm.invariants=32 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_axis_h32_foldtrn: the design of block 30, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=8 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_h32_foldtrn: the design of block 31, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_h32 \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_axis_h32_foldtrn: the design of block 32, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_beta3e-07

# ========================================================================
# vn_hgq  nconst=16  (the designs of blocks 19 and 24 with JEDI-linear's recipe)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 19) with JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every 50 epochs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=50 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 (block 24) with JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every 50 epochs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=50 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_jedirecipe

# ========================================================================
# vn  nconst=16  (the two-block network with the full-axis offset)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, two blocks, full-axis offset axis:
# the network of runvn_train.sh, the leader's eta and phi from the full jet's axis
# as two more first-block scalars
# hand-written: best trial 155 of vn_nconst16_augmentation_none with the offset
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=2 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/vn/nconst16/baseline_axis

# ========================================================================
# vn_hgq  nconst=16  (the designs of blocks 19 and 24 with JEDI-linear's recipe, a checkpoint every epoch)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 19) with JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 (block 24) with JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_jedirecipe_everyepoch

# ========================================================================
# vn_hgq  nconst=16  (the designs of blocks 19 and 24 with trained input words, JEDI-linear's recipe, a checkpoint every epoch)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 19) with trained input words and JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.quantisation.trained_words=true \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_trainedwords_jedirecipe_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 (block 24) with trained input words and JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.quantisation.trained_words=true \
#     algorithm.scalar_channels=128 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_everyepoch

# ========================================================================
# vn_hgq  nconst=50 and 150  (the designs of blocks 33 to 36 with JEDI-linear's recipe, a checkpoint every epoch)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 33) with the trigger's fixed words and JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_h32 \
#     algorithm.invariants=32 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_jedirecipe_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design with the full-axis offset (block 34) with trained input words and JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=8 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.quantisation.trained_words=true \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 35) with the trigger's fixed words and JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_h32 \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_jedirecipe_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design with the full-axis offset (block 36) with trained input words and JEDI-linear's recipe: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.quantisation.trained_words=true \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_everyepoch

# ========================================================================
# vn_hgq  nconst=16, 50 and 150  (blocks 40, 43 and 44 to 47 at a peak learning rate of 1e-3)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 19) with JEDI-linear's recipe at a peak learning rate of 1e-3: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=1e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_lr1e-3_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 (block 24) with trained input words and JEDI-linear's recipe at a peak learning rate of 1e-3: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.quantisation.trained_words=true \
#     algorithm.scalar_channels=128 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     algorithm.scheduler.initial_learning_rate=1e-3 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 33) with the trigger's fixed words and JEDI-linear's recipe at a peak learning rate of 1e-3: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_h32 \
#     algorithm.invariants=32 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=1e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design with the full-axis offset (block 34) with trained input words and JEDI-linear's recipe at a peak learning rate of 1e-3: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=8 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.quantisation.trained_words=true \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=1e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (block 35) with the trigger's fixed words and JEDI-linear's recipe at a peak learning rate of 1e-3: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_h32 \
#     algorithm.invariants=8 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=1e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design with the full-axis offset (block 36) with trained input words and JEDI-linear's recipe at a peak learning rate of 1e-3: 7000 epochs, ramped beta, restarting cosine, a checkpoint every epoch
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.quantisation.trained_words=true \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=1e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     data.batch_size=2790 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=7000 \
#     hydra.run.dir=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch
