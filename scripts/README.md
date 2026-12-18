# Scripts

Run everything from the repository root.

| Directory      | Contents                                                                                                                                                                              |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `experiments/` | The command catalogues of both data sets, `hls4ml/` and `top_tagging/`; the submitters that run them; the tools that write catalogues, follow searches and pick quantised checkpoints |
| `analysis/`    | The scripts that turn evaluations and synthesis runs into the released results files                                                                                                  |
| `synthesis/`   | The synthesis of quantised designs with alkaid, Verilator and Vivado, and the catalogue of its commands                                                                               |

`setup.sh` and `symbolink.sh` prepare a clone, as the top-level `README.md` describes.
`experiments/submit_search_ngt.sh` and the `Dockerfile` at the repository root serve a Kubernetes deployment; nothing else needs them.

## Catalogues

A catalogue `run<row>_{search,train,eval}.sh` holds the exact commands behind the results, as commented-out blocks.
There is one block per run or, in a search catalogue, one per study.
Running the file does nothing.
A block opens at a line `# python3 src/train.py` or `# python3 src/eval.py` and ends at the first line without a trailing backslash.

Where the catalogues sit:

- those of the five grid rows (the paper's five FPGA architectures: `deepsets`, `mlp`, `jetformer`, `linformer`, `jedi_linear`) in one directory per feature set, `px_py_pz_e/`, `pt_eta_phi/` and `pt_etarel_phirel/`;
- those of every other row at the data set's root;
- those of the quantised designs of top tagging in `top_tagging/quantised/`.

How many blocks a catalogue has:

- on hls4ml, a grid row has 21 (three constituent counts times seven regimes), a symmetry-embedded or moment row three, and a jet-level row one;
- `runpelican_lorentz_search.sh` has two, since that row takes PELICAN's optimum at N = 150 from its experiment config;
- on top tagging, a grid row has seven and every other row one;
- the quantised, float32 and one-block search catalogues describe their blocks in their headers.

The submitters `submit_search.sh`, `submit_train.sh` and `submit_eval.sh` parse a catalogue and run the blocks it selects.
The runs are detached and log under `logs/submit/` or `logs/searches/`.

- `--list` shows the blocks, and `--dry-run` prints their commands. Neither needs the environment or the data.
- `--only` selects blocks by a substring of their label, `<row>_nconst<N>_<regime>` (for example `nconst150` or `symm_so2`), or by their index from 1. Blocks that share a label, as in the quantised catalogues and the two `runvn_cheap_search.sh`, are selected by index alone.
- `--gpu <i>` rewrites `trainer.devices`.
- Overrides after the file name are appended to every command.
- `submit_train.sh --folds 5 --gpus <list>` trains each block's main run and then its five folds.
- `submit_search.sh --tag <t>` names a driver when several sweep one study.

`experiments/make_train_catalogues.py` generates every `*_train.sh` and `*_eval.sh` of the searched rows from their study databases.
Each block carries the best of the first 200 completed trials of its study (100 on top tagging).
For the top-tagging rows on published recipes, it writes the blocks from their experiment configs.
Regenerate these catalogues; do not edit them.
`--dataset top_tagging` writes the top-tagging catalogues, `--features pt,eta,phi` those of another feature set, and `--dry-run` reports what would change.

Every other catalogue is hand-written: the search catalogues, `runvn_hgq_*`, `runjedi_linear_hgq_*`, `runvn_pairs_*`, `runfp32_eval.sh` and `top_tagging/quantised/`.
`synthesis/runsynthesis.sh` has the same form, but its blocks call `synthesise_vn.py` and no submitter parses them: copy a block to run it.

A dry run shows what a submitter would launch:

```bash
bash scripts/experiments/submit_train.sh --dry-run --only baseline scripts/experiments/hls4ml/px_py_pz_e/rundeepsets_train.sh
```

## Pipeline

```
experiments/<data set>/[<label>/]run<row>_search.sh
  |  experiments/submit_search.sh  (top tagging: experiments/enqueue_hls4ml_optima.py first)
  v
logs/optuna/<data set>/[<label>/]<row>.db
  |  experiments/make_train_catalogues.py [--dataset top_tagging] [--features ...]
  v
experiments/<data set>/[<label>/]run<row>_{train,eval}.sh
  |  experiments/submit_train.sh --folds 5 --gpus <list>
  v
logs/train/<data set>/[<label>/]<row>/nconst<N>/<regime>/checkpoint_manifest.json
  |  experiments/submit_eval.sh
  v
results/[top_tagging/]<label or subdir>/results_table_{baseline,augmentation,symm_loss}.csv
logs/eval/<data set>/[<label>/]<row>/nconst<N>/<regime>/outputs/*.npz
  |  analysis/collect_params.py, analysis/top_tagging_summary.py --csv,
  |  the quantised chain and analysis/fpga_tables.py (README.md)
  v
notebooks/inputs/results/
  |  notebooks/tables/make_tables.wls, notebooks/section5.nb
  v
the paper's tables and Figs 3 and 4
```

`<label>` is the feature set of a grid row.
Its catalogues and results always sit under `<label>/`.
Its databases and logs do so too, except on the data set's default set (`px_py_pz_e` on hls4ml, `pt_etarel_phirel` on top tagging).
The other rows write their results to directories of their own, such as `embedded/`, `jet_level/` and `quantised/`.

## Script manifest

| File                                   | Purpose                                                                                                                                                   |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `experiments/submit_search.sh`         | Launches the Optuna drivers of a search catalogue; `--tag`.                                                                                               |
| `experiments/submit_search_ngt.sh`     | Several workers of one study inside one Kubernetes pod.                                                                                                   |
| `experiments/submit_train.sh`          | Runs a train catalogue as a queue, or each block's main run and folds under `--folds`.                                                                    |
| `experiments/submit_eval.sh`           | Runs an eval catalogue as a queue; flags a block whose manifest is missing.                                                                               |
| `experiments/lib.sh`                   | The block parser and helpers of the three submitters.                                                                                                     |
| `experiments/make_train_catalogues.py` | Writes the train and eval catalogues from the study databases; `--dataset`, `--features`, `--dry-run`.                                                    |
| `experiments/enqueue_hls4ml_optima.py` | Enqueues the hls4ml optimum at N = 150 as the first trial of each top-tagging study; `--features`, `--dry-run`.                                           |
| `experiments/sweep_status.py`          | Completed trials of each study against its target, live drivers and the commands to finish; `--dataset`, `--features`.                                    |
| `experiments/quantised_picks.py`       | Picks the checkpoint of a quantised training: `candidates`, `front`, `pick`, `pick-hw`.                                                                   |
| `analysis/common.py`                   | Path set-up and the CSV writer of the analysis scripts; not a script.                                                                                     |
| `analysis/collect_params.py`           | Parameter count of every hls4ml main training run, from MLflow; `--out`.                                                                                  |
| `analysis/top_tagging_summary.py`      | The top-tagging figures the papers quote, per evaluation, beside the published ones; `--csv`.                                                             |
| `analysis/fpga_tables.py`              | The FPGA comparison tables and `vivado_final.csv`, from the evaluations and synthesis rows of `fpga_designs.csv`.                                         |
| `analysis/fpga_designs.csv`            | The designs of the FPGA tables, each with its evaluation and synthesis directories.                                                                       |
| `analysis/input_words.py`              | Macro accuracy of floating-point networks on their inputs and on the trigger's words; `--out`.                                                            |
| `synthesis/synthesise_vn.py`           | Compiles an exported quantised design with alkaid, checks it, co-simulates it and implements it, appending one row to `synthesis.csv`; `--estimate-only`. |
| `synthesis/runsynthesis.sh`            | The synthesis commands of the designs of Tabs 3, 12, 15 and 16 and of JEDI-linear's 2 ns builds.                                                          |
| `synthesis/requirements.txt`           | The environment of `synthesise_vn.py` on a machine without the project's.                                                                                 |
| `setup.sh`                             | Creates the working directories and `.env`, which it never overwrites.                                                                                    |
| `symbolink.sh`                         | Replaces `data/`, `logs/` and `results/` with links to the locations `.env` names; destructive.                                                           |
