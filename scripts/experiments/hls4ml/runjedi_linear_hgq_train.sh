#!/usr/bin/env bash
# ========================================================================
# JEDI_LINEAR_HGQ TRAINING COMMANDS
# ========================================================================
# Nine train runs, the first eight of JEDI-linear as published (Table II of
# arXiv:2508.15468), its network, quantisers and recipe ported to HGQ2 and
# trained from scratch: the four variants below at 16 constituents (blocks 1 to
# 4), then the first two, the rows of the comparison with the vector neurons, at
# 50 (blocks 5 and 6) and at 150 (blocks 7 and 8). At 150 the kept constituents
# are the whole jet, and the two axes coincide. Blocks 1, 2 and 5 to 8 were
# also fitted on five folds (submit_train.sh --folds 5).
# Hand-written: jedi_linear_hgq has no study, so
# scripts/experiments/make_train_catalogues.py neither writes nor regenerates
# this file.
# Baseline only: the Keras step computes no SCL, and setup() refuses it.
# The recipe is in the configs, not the blocks (7000 epochs, batches of 2790, Adam at
# 3e-3 under CosineRestarts, beta ramped from 2e-08 to 3e-06 through
# algorithm.beta_schedule); a block carries its variant alone, and a checkpoint
# every epoch, as HGQ2's ParetoFront keeps them in the published code: the
# design is picked among the checkpoints on the front of validation accuracy
# against EBOPs (baseline_<variant>_allepochs).
# The variants:
# 1. axis_trained, the reproduction: etarel and phirel measured from the full
#    jet's axis (data.full_axis=true), the rows standardised and their words
#    trained by HGQ2, as published.
# 2. kept_words: the axis of the kept constituents and the trigger's fixed
#    p_T and angle words, the like-for-like row against the vector neurons.
# 3. abs_words: no axis, the absolute [pt, eta, phi] as fixed words, the
#    angle word (1, 2, 8) so that it holds phi.
# 4. kept_trained: the kept axis with standardised rows and trained words.
#    Variant 1 minus 4 is the cost of the kept axis, 4 minus 2 that of the
#    fixed words.
# The paper uses variants 1 and 2 alone: blocks 3 and 4 record an earlier study
# of the inputs.
# The blocks of one constituent count share the label
# jedi_linear_hgq_nconst<N>_baseline: select them with --only <index>, not by
# name.
# Block 9 trains the float jedi_linear at 16 on [pt, etarel, phirel], at the
# best trial of its study, with etarel and phirel measured from the full jet's
# axis (data.full_axis=true), its main run alone (baseline_axis). With block 39
# of runvn_hgq_train.sh it separates the full axis, on which the published
# JEDI-linear's inputs are measured, from its 7000-epoch recipe.
#
# Every command is commented out: copy one to run it by hand, or feed the whole
# file to scripts/experiments/submit_train.sh, which runs them under nohup.

# ========================================================================
# jedi_linear_hgq  nconst=16  (JEDI-linear as published)
# ========================================================================

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=16  baseline  (method=augmentation, group=none)  axis_trained
# the reproduction: etarel and phirel from the full jet's axis, standardised,
# the words trained by HGQ2, as published
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=standardised \
#     data.features='[pt,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst16/baseline_axis_trained_allepochs

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=16  baseline  (method=augmentation, group=none)  kept_words
# etarel and phirel from the kept constituents' axis, the trigger's fixed
# words: the like-for-like row against the vector-neuron designs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=words \
#     data.features='[pt,etarel,phirel]' \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[1] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_words_allepochs

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=16  baseline  (method=augmentation, group=none)  abs_words
# no axis: the absolute [pt, eta, phi] as the trigger's fixed words, the
# angle word (1, 2, 8)
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=words \
#     algorithm.quantisation.angle_kif='[1,2,8]' \
#     data.features='[pt,eta,phi]' \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[2] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst16/baseline_abs_words_allepochs

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=16  baseline  (method=augmentation, group=none)  kept_trained
# etarel and phirel from the kept constituents' axis, standardised, the
# words trained by HGQ2
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=standardised \
#     data.features='[pt,etarel,phirel]' \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[3] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_trained_allepochs

# ========================================================================
# jedi_linear_hgq  nconst=50  (the two variants of the comparison with the vector neurons)
# ========================================================================

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=50  baseline  (method=augmentation, group=none)  axis_trained
# the reproduction: etarel and phirel from the full jet's axis, standardised,
# the words trained by HGQ2, as published
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=standardised \
#     data.features='[pt,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst50/baseline_axis_trained_allepochs

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=50  baseline  (method=augmentation, group=none)  kept_words
# etarel and phirel from the kept constituents' axis, the trigger's fixed
# words: the like-for-like row against the vector-neuron designs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_50 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=words \
#     data.features='[pt,etarel,phirel]' \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[1] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst50/baseline_kept_words_allepochs

# ========================================================================
# jedi_linear_hgq  nconst=150  (the two variants of the comparison with the vector neurons)
# ========================================================================

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=150  baseline  (method=augmentation, group=none)  axis_trained
# the reproduction: etarel and phirel from the full jet's axis, standardised,
# the words trained by HGQ2, as published
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=standardised \
#     data.features='[pt,etarel,phirel]' \
#     data.full_axis=true \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst150/baseline_axis_trained_allepochs

# ------------------------------------------------------------------------
# jedi_linear_hgq  nconst=150  baseline  (method=augmentation, group=none)  kept_words
# etarel and phirel from the kept constituents' axis, the trigger's fixed
# words: the like-for-like row against the vector-neuron designs
# hand-written, no study
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_hgq_150 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.inputs=words \
#     data.features='[pt,etarel,phirel]' \
#     +callbacks.model_checkpoint.every_n_epochs=1 \
#     callbacks.model_checkpoint.save_top_k=-1 \
#     trainer=gpu \
#     trainer.devices=[1] \
#     hydra.run.dir=logs/train/hls4ml/jedi_linear_hgq/nconst150/baseline_kept_words_allepochs

# ========================================================================
# jedi_linear  nconst=16  (in float on the full jet's axis)
# ========================================================================

# ------------------------------------------------------------------------
# jedi_linear  nconst=16  baseline  (method=augmentation, group=none)  axis
# etarel and phirel from the full jet's axis, in float
# hand-written: best trial 107 of jedi_linear_nconst16_augmentation_none on
# [pt, etarel, phirel]
# ------------------------------------------------------------------------
# python3 src/train.py \
#     experiment=hls4ml/jedi_linear_16 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     fold=null \
#     algorithm.aggregation=sum \
#     algorithm.head_layers='[32,32,16]' \
#     algorithm.hidden=128 \
#     algorithm.optimizer.lr=0.003110744733957464 \
#     algorithm.optimizer.weight_decay=1e-06 \
#     data.features='[pt,etarel,phirel]' \
#     data.full_axis=true \
#     trainer=gpu \
#     trainer.devices=[0] \
#     hydra.run.dir=logs/train/hls4ml/pt_etarel_phirel/jedi_linear/nconst16/baseline_axis
