#!/usr/bin/env bash
# ========================================================================
# JEDI-LINEAR WITH MOMENTS: TOP-TAGGING HYPERPARAMETER SEARCH COMMANDS
# ========================================================================
# JEDI-linear with the jet moments, on [pt, etarel, phirel], of the
# leading 100 constituents of the top-tagging reference set
# (Zenodo 2603256), in the baseline regime alone. One Optuna driver: one
# study of 100 trials of 50 epochs each, in a space narrowed around the
# optimum of the row's hls4ml N = 150 study on the same features. Before
# any driver starts, scripts/experiments/enqueue_hls4ml_optima.py enqueues
# that optimum as the first trial. The objective is the main run's clean
# val/acc_best.
#
# No block sets data.features: the experiment config sets
# [pt, etarel, phirel], the network's own columns. Trials run at
# data.n_folds=1 with callbacks=search, so they draw no figure and never
# write to results/. The study name is not on the command line:
# configs/hparams_search/top_tagging/jedi_linear_moments_optuna.yaml
# derives it from the regime as
# top_tagging_jedi_linear_moments_nconst100_augmentation_none and keeps it
# in logs/optuna/top_tagging/jedi_linear_moments.db.
#
# Hand-maintained, unlike the train and eval catalogues. Every command is
# commented out; feed the whole file to scripts/experiments/submit_search.sh.

# ========================================================================
# jedi_linear_moments  nconst=100
# ========================================================================

# ------------------------------------------------------------------------
# jedi_linear_moments  nconst=100  baseline  (method=augmentation, group=none)
# ------------------------------------------------------------------------
# python3 src/train.py \
#     -m \
#     experiment=top_tagging/jedi_linear_moments_100 \
#     hparams_search=top_tagging/jedi_linear_moments_optuna \
#     hydra.sweeper.n_trials=100 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     data.n_folds=1 \
#     callbacks=search \
#     logger=none \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=50
