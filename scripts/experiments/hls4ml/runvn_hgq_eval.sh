#!/usr/bin/env bash
# ========================================================================
# VN_HGQ EVALUATION COMMANDS
# ========================================================================
# The evaluations of the trainings of runvn_hgq_train.sh, one per training block
# but 44 to 47, and a second pick of block 53. Hand-written: vn_hgq has no
# study, so scripts/experiments/make_train_catalogues.py neither writes nor
# regenerates this file. Baseline only: the vector neurons embed the symmetry.
# The FPGA comparison with JEDI-linear uses blocks 44 to 50, the picks of
# training blocks 48 to 53; the latency ablation uses blocks 5, 10 to 13 and 15
# and the float blocks 1, 6 to 9 and 14. The other blocks record earlier
# designs.
# Each quantised block repeats its training block's overrides and runs Keras in
# float64 (algorithm.floatx) on the CPU (algorithm.jax_platform), where it
# reproduces the fixed-point arithmetic exactly; on a GPU, XLA's float64 2**f is
# off by an ulp for some f, and some jets round otherwise. It writes
# outputs/main_hgq/ beside the probe's outputs/main.npz, the input of
# scripts/synthesis/synthesise_vn.py. Every block writes its row, named by
# algorithm.name, to results/quantised/, the float blocks through
# results_table.subdir. The blocks on the full jet's axis run with the probe
# off: a transform rebases etarel and phirel on the kept constituents, so their
# invariance figures would mean nothing.
# The blocks of one row and constituent count share a label, so select them with
# --only <index>, never by name.
#
# Block 1 evaluates the float reference and blocks 2 to 5 its fine-tunes at each
# beta (rows vn_hgq_beta<tag>). Blocks 6 to 15 evaluate the latency ablation,
# the float variants (rows vn_<tag>) and their fine-tunes at beta=3e-07 (rows
# vn_hgq_<tag>_beta3e-07), and blocks 16 to 20 the further variants and their
# fine-tunes with folded normalisations and truncating data lanes (rows
# vn_hgq_<tag>_foldtrn_beta3e-07).
# Blocks 21 to 24 evaluate the full-axis designs A1 and A2 (rows vn_axis_<tag>
# and vn_hgq_axis_<tag>_foldtrn_beta3e-07), blocks 25 to 28 the beta scan and
# the learning-rate check, and blocks 29 to 36 the designs at 50 and 150
# constituents (tags cheap_h32 and cheap_axis_h32; the row's nconstituents tells
# the counts apart). Block 37 evaluates training block 39, the two-block network
# with the full-axis offset (row vn_axis).
# Blocks 38 and 39 evaluate one checkpoint each (ckpt_path) of training blocks
# 37 and 38: of the epochs on the design's front of accuracy against EBOPs
# within 2 points of its best test accuracy, the one whose stage count at the
# published JEDI-linear's 2 ns pipelining is nearest that of its Tables I and
# II.
# Blocks 40 to 43 evaluate training blocks 40 to 43, picked as the published
# JEDI-linear picks its own: the point of the front of calibrated validation
# accuracy against traced EBOPs nearest 57 237 EBOPs, through the manifests that
# scripts/experiments/quantised_picks.py writes to <run dir>/picks/target57237
# for the main run and each fold.
# Blocks 44 to 49 evaluate training blocks 48 to 53, the designs of the
# comparison, picked by the rule of the vector neurons: the most accurate point
# of the calibrated front whose latency at a 5 ns clock, as
# scripts/synthesis/synthesise_vn.py --estimate-only estimates it, is at most
# 100 ns (picks/best100ns, which quantised_picks.py pick-hw writes). Block 50
# evaluates a second pick of the main run of training block 53, the most
# accurate under 95 ns (picks/best95ns), made from the evaluations and estimates
# of its 100 ns pick.
#
# Every command is commented out: copy one to run it by hand, or feed the whole
# file to scripts/experiments/submit_eval.sh, which runs them under nohup.

# ========================================================================
# vn  nconst=16  (the float reference)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block: the float reference the quantised blocks
# start from
# hand-written: the study's best at nconst=16 with num_blocks=1
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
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
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block

# ========================================================================
# vn_hgq  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-08
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=1e-08 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_beta1e-08 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta1e-08 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_beta1e-08

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-08
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-08 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_beta3e-08 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta3e-08 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_beta3e-08

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-07
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=1e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_beta1e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta1e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_beta1e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_beta3e-07

# ========================================================================
# latency ablation of the one-block network  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate:
# no channel gate
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_nogate \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_nogate

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32:
# no gate, head [32]
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_nogate_h32 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32 \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_nogate_h32

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_mlp1:
# no gate, head [32], one-layer scalar MLP
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.name=vn_nogate_h32_mlp1 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1 \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_mlp1_nostream:
# no gate, head [32], one-layer scalar MLP, no stream
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.name=vn_nogate_h32_mlp1_nostream \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate:
# no channel gate
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32:
# no gate, head [32]
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32 \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1:
# no gate, head [32], one-layer scalar MLP
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1 \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.mlp_layers=1 \
#     algorithm.name=vn_hgq_nogate_h32_mlp1_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1_nostream:
# no gate, head [32], one-layer scalar MLP, no stream
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.mlp_layers=1 \
#     algorithm.name=vn_hgq_nogate_h32_mlp1_nostream_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_beta3e-07

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_mlp1_nostream_notensor:
# no gate, head [32], one-layer scalar MLP, no stream, no tensor invariants
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.mlp_layers=1 \
#     algorithm.name=vn_nogate_h32_mlp1_nostream_notensor \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=0 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream_notensor \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream_notensor

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1_nostream_notensor:
# no gate, head [32], one-layer scalar MLP, no stream, no tensor invariants
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream_notensor \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.mlp_layers=1 \
#     algorithm.name=vn_hgq_nogate_h32_mlp1_nostream_notensor_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=0 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_notensor_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_notensor_beta3e-07

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_nostream:
# no gate, head [32], no stream, the two-layer scalar MLP kept
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_nogate_h32_nostream \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, latency ablation nogate_h32_nostream_wide:
# no gate, head [32], no stream, at the widths of the vn study's best
# one-block trial (8 vector channels, 64 scalar channels, 32 forms, 2 tensors)
# hand-written: the float reference with the switches of the variant
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.name=vn_nogate_h32_nostream_wide \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=64 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=8 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream_wide \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream_wide

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_mlp1_nostream_foldtrn:
# no gate, head [32], one-layer scalar MLP, no stream, folded
# normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_mlp1_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.mlp_layers=1 \
#     algorithm.name=vn_hgq_nogate_h32_mlp1_nostream_foldtrn_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_foldtrn_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_mlp1_nostream_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_nostream_foldtrn:
# no gate, head [32], no stream, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# latency ablation nogate_h32_nostream_wide_foldtrn:
# no gate, head [32], no stream, the one-block search's widths, folded
# normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream_wide \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_wide_foldtrn_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=64 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=8 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_wide_foldtrn_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_wide_foldtrn_beta3e-07

# ========================================================================
# vn and vn_hgq  nconst=16  (the full-axis offset, A1 and A2)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, full-axis offset axis_a1:
# no gate, no stream, head [64,32], 128 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: trial 134 of vn_cheap_axis_nconst16_augmentation_none
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_axis_a1 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.007221469209238472 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a1 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_axis_a1

# ------------------------------------------------------------------------
# vn nconst=16 baseline, one block, full-axis offset axis_a2:
# no gate, no stream, head [32], 128 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: the best head-[32] trial of vn_cheap_axis_nconst16_augmentation_none
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.name=vn_axis_a2 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.008220876046413613 \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_1block_axis_a2

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# full-axis offset axis_a1_foldtrn:
# the design of block 21, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[64,32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a1 \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_axis_a1_foldtrn_beta3e-07 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=2 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a1_foldtrn_beta3e-07 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a1_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# full-axis offset axis_a2_foldtrn:
# the design of block 22, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_axis_a2_foldtrn_beta3e-07 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_beta3e-07 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_beta3e-07

# ========================================================================
# vn_hgq  nconst=16  (the beta scan and the learning-rate check of training blocks 19 and 24)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-07
# the design without the axis offset (training block 19) at beta=1e-07
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=1e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_beta1e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta1e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta1e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-08
# the design without the axis offset (training block 19) at beta=3e-08
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-08 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_beta3e-08 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta3e-08 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_beta3e-08

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=1e-07
# A2 (training block 24) at beta=1e-07
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta=1e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_axis_a2_foldtrn_beta1e-07 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_beta1e-07 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_beta1e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta=3e-07
# the design without the axis offset (training block 19) at beta=3e-07, the fine-tune starting at a third of the learning rate
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_lr3e-04_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.scheduler.initial_learning_rate=3.0e-4 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_lr3e-04_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_lr3e-04_beta3e-07

# ========================================================================
# vn  nconst=50 and 150  (the one-block search's head-[32] designs, without and with the offset)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=50 baseline, one block, cheap_h32:
# no gate, no stream, head [32], 32 scalar channels
# hand-written: trial 123 of vn_cheap_nconst50_augmentation_none
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.name=vn_cheap_h32 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.008837575109767657 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_h32 \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst50/baseline_1block_cheap_h32

# ------------------------------------------------------------------------
# vn nconst=50 baseline, one block, cheap_axis_h32:
# no gate, no stream, head [32], 32 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: trial 130 of vn_cheap_axis_nconst50_augmentation_none
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_cheap_axis_h32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.00599615570775775 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32

# ------------------------------------------------------------------------
# vn nconst=150 baseline, one block, cheap_h32:
# no gate, no stream, head [32], 32 scalar channels
# hand-written: trial 153 of vn_cheap_nconst150_augmentation_none
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_cheap_h32 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.009926512074188387 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_h32 \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst150/baseline_1block_cheap_h32

# ------------------------------------------------------------------------
# vn nconst=150 baseline, one block, cheap_axis_h32:
# no gate, no stream, head [32], 32 scalar channels, the leader's eta and
# phi from the full jet's axis as two more first-block scalars
# hand-written: trial 162 of vn_cheap_axis_nconst150_augmentation_none
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.invariants=32 \
#     algorithm.name=vn_cheap_axis_h32 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.lr=0.006499577920199478 \
#     algorithm.optimizer.weight_decay=0.01 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32

# ========================================================================
# vn_hgq  nconst=50 and 150  (their fine-tunes at beta=3e-07, folded normalisations, truncating data lanes)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_h32_foldtrn: the design of block 29, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_h32 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_h32_foldtrn_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_axis_h32_foldtrn: the design of block 30, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_axis_h32_foldtrn_beta3e-07 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=8 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_beta3e-07 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_h32_foldtrn: the design of block 31, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_h32 \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_h32_foldtrn_beta3e-07 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_beta3e-07 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_beta3e-07

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta=3e-07
# cheap_axis_h32_foldtrn: the design of block 32, folded normalisations, truncating data lanes
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta=3e-07 \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_axis_h32_foldtrn_beta3e-07 \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_beta3e-07 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_beta3e-07

# ========================================================================
# vn  nconst=16  (the two-block network with the full-axis offset)
# ========================================================================

# ------------------------------------------------------------------------
# vn nconst=16 baseline, two blocks, full-axis offset axis:
# the network of runvn_train.sh, the leader's eta and phi from the full jet's axis
# as two more first-block scalars
# hand-written: best trial 155 of vn_nconst16_augmentation_none with the offset
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.dropout=0.0 \
#     algorithm.head_layers='[64,32]' \
#     algorithm.invariants=8 \
#     algorithm.name=vn_axis \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=2 \
#     algorithm.optimizer.lr=0.004986660327956767 \
#     algorithm.optimizer.weight_decay=0.05 \
#     algorithm.scalar_channels=32 \
#     algorithm.stream_channels=8 \
#     algorithm.tensor_invariants=4 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn/nconst16/baseline_axis \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     results_table.subdir=quantised \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn/nconst16/baseline_axis

# ========================================================================
# vn_hgq  nconst=16  (the designs of training blocks 19 and 24 with JEDI-linear's recipe, the picked checkpoints)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset with JEDI-linear's recipe (training block 37), the checkpoint of epoch 1099
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_jedirecipe_epoch1099 \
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
#     ckpt_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe/checkpoints/epoch_1099.ckpt \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_epoch1099

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 with JEDI-linear's recipe (training block 38), the checkpoint of epoch 1899
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_axis_a2_foldtrn_jedirecipe_epoch1899 \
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
#     callbacks.invariance_metric.probe=false \
#     ckpt_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_jedirecipe/checkpoints/epoch_1899.ckpt \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_jedirecipe_epoch1899

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (training block 40) with JEDI-linear's recipe and a checkpoint every epoch, its pick nearest 57 237 EBOPs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_jedirecipe_everyepoch \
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
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_everyepoch/picks/target57237 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_everyepoch_target57237

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 (training block 41) with JEDI-linear's recipe and a checkpoint every epoch, its pick nearest 57 237 EBOPs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_axis_a2_foldtrn_jedirecipe_everyepoch \
#     algorithm.nbr_feats=5 \
#     algorithm.num_blocks=1 \
#     algorithm.optimizer.global_clipnorm=null \
#     algorithm.optimizer.weight_decay=0.0 \
#     algorithm.quantisation.fold_norm=true \
#     algorithm.quantisation.round_mode=TRN \
#     algorithm.scalar_channels=128 \
#     algorithm.scheduler._target_=src.algorithms.utils.keras_schedules.CosineRestarts \
#     algorithm.scheduler.alpha=3.3333333e-4 \
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_jedirecipe_everyepoch/picks/target57237 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_jedirecipe_everyepoch_target57237

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset with trained input words (training block 42) with JEDI-linear's recipe and a checkpoint every epoch, its pick nearest 57 237 EBOPs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_trainedwords_jedirecipe_everyepoch \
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
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_trainedwords_jedirecipe_everyepoch/picks/target57237 \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_trainedwords_jedirecipe_everyepoch_target57237

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 with trained input words (training block 43) with JEDI-linear's recipe and a checkpoint every epoch, its pick nearest 57 237 EBOPs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_axis_a2_foldtrn_trainedwords_jedirecipe_everyepoch \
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
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=3e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_everyepoch/picks/target57237 \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_everyepoch_target57237

# ========================================================================
# vn_hgq  nconst=16, 50 and 150  (the designs of the comparison at a peak learning rate of 1e-3, picked under 100 ns)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (training block 48) with JEDI-linear's recipe at a peak learning rate of 1e-3 and a checkpoint every epoch, its pick the most accurate under 100 ns
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_nogate_h32_nostream \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_nogate_h32_nostream_foldtrn_jedirecipe_lr1e-3_everyepoch \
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
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_lr1e-3_everyepoch/picks/best100ns \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns

# ------------------------------------------------------------------------
# vn_hgq  nconst=16  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# A2 with trained input words (training block 49) with JEDI-linear's recipe at a peak learning rate of 1e-3 and a checkpoint every epoch, its pick the most accurate under 100 ns
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst16/baseline_1block_axis_a2 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_axis_a2_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch \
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
#     +algorithm.scheduler.cycles=70 \
#     +algorithm.scheduler.flat_fraction=0.1 \
#     algorithm.scheduler.initial_learning_rate=1e-3 \
#     algorithm.stream_channels=0 \
#     algorithm.tensor_invariants=1 \
#     algorithm.vector_channels=16 \
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch/picks/best100ns \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (training block 50) with JEDI-linear's recipe at a peak learning rate of 1e-3 and a checkpoint every epoch, its pick the most accurate under 100 ns
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_h32 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch \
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
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch/picks/best100ns \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns

# ------------------------------------------------------------------------
# vn_hgq  nconst=50  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design with the full-axis offset and trained input words (training block 51) with JEDI-linear's recipe at a peak learning rate of 1e-3 and a checkpoint every epoch, its pick the most accurate under 100 ns
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst50/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch \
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
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch/picks/best100ns \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design without the axis offset (training block 52) with JEDI-linear's recipe at a peak learning rate of 1e-3 and a checkpoint every epoch, its pick the most accurate under 100 ns
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_h32 \
#     algorithm.invariants=8 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch \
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
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch/picks/best100ns \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design with the full-axis offset and trained input words (training block 53) with JEDI-linear's recipe at a peak learning rate of 1e-3 and a checkpoint every epoch, its pick the most accurate under 100 ns
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch \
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
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch/picks/best100ns \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns

# ========================================================================
# vn_hgq  nconst=150  (the full-axis design picked under 95 ns)
# ========================================================================

# ------------------------------------------------------------------------
# vn_hgq  nconst=150  baseline  (method=augmentation, group=none)  beta 2e-08 -> 3e-06
# the design with the full-axis offset and trained input words (training block 53), its
# main run's pick the most accurate under 95 ns, from the candidate evaluations
# and estimates of the 100 ns pick of the block above:
# python3 scripts/experiments/quantised_picks.py pick-hw \
#     logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch \
#     <evaluations> \
#     95 \
#     logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch/picks/best95ns
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/eval.py \
#     experiment=hls4ml/vn_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     algorithm.axis_offset=true \
#     algorithm.beta_schedule='[[0,2e-8,linear],[2000,3e-7,log],[7000,3e-6,constant]]' \
#     algorithm.dropout=0.0 \
#     algorithm.floatx=float64 \
#     algorithm.gate=false \
#     algorithm.head_layers='[32]' \
#     algorithm.init_from=logs/train/hls4ml/vn/nconst150/baseline_1block_cheap_axis_h32 \
#     algorithm.invariants=32 \
#     algorithm.jax_platform=cpu \
#     algorithm.name=vn_hgq_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best95ns \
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
#     callbacks.invariance_metric.probe=false \
#     checkpoint_manifest_path=logs/train/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch/picks/best95ns/checkpoint_manifest.json \
#     data.features='[pt,eta,phi,etarel,phirel]' \
#     data.full_axis=true \
#     results_table.invariance_metric=tv \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best95ns
