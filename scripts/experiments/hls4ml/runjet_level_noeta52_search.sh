#!/usr/bin/env bash
# ========================================================================
# JET-LEVEL OBSERVABLES WITHOUT ETA (52): HYPERPARAMETER SEARCH COMMANDS
# ========================================================================
# The MLP on the record's jet-level observables less the jet
# pseudorapidity j_eta, standardised with the mean and standard deviation of
# its training split: the ceiling for the rows exact under the beam boost,
# which cannot see it.
# The observables are computed upstream from the whole jet and never
# transformed, so the row runs the baseline alone, labelled with the one
# constituent count that never truncates the jet: 1 study of 200 trials.
#
# No block sets data.features: the datamodule of configs/data/jet_level.yaml
# reads the observables off the record's shards. Trials run at
# data.n_folds=1 with callbacks=search, so they draw no figure and never
# write to results/. The study name is not on the command line:
# configs/hparams_search/hls4ml/jet_level_noeta52_optuna.yaml derives it
# from the regime as jet_level_noeta52_nconst150_augmentation_none. The
# space is that of the constituent MLP, mlp_optuna.yaml.
#
# Hand-maintained, unlike the train and eval catalogues. Every command is
# commented out; feed the whole file to scripts/experiments/submit_search.sh.

# ========================================================================
# jet_level_noeta52  nconst=150
# ========================================================================

# ------------------------------------------------------------------------
# jet_level_noeta52  nconst=150  baseline  (method=augmentation, group=none)
# ------------------------------------------------------------------------
# python3 src/train.py \
#     -m \
#     experiment=hls4ml/jet_level_noeta52_150 \
#     hparams_search=hls4ml/jet_level_noeta52_optuna \
#     hydra.sweeper.n_trials=200 \
#     data.method=augmentation \
#     data.augmentation_scheme=none \
#     data.n_folds=1 \
#     callbacks=search \
#     logger=none \
#     trainer=gpu \
#     trainer.devices=[0] \
#     trainer.max_epochs=50
