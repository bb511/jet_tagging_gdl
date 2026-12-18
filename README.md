# Affordable Symmetries for Ultrafast Jet Tagging

This repository holds the code of the paper below.
The paper measures what symmetries are worth to a jet tagger, on the hls4ml LHC jet data set and on the top-quark tagging reference set.
Five taggers from the FPGA literature learn a symmetry from data augmentation or from a symmetry-consistency loss (SCL), and are compared with architectures that embed one.
The symmetries are rotations about the beam, boosts along it and, as a control, three-dimensional rotations.
The paper then builds lifted vector neurons (LVN), a network that is exact under rotations about the beam and, for massless constituents, under boosts along it, and synthesises its quantised version on an FPGA beside JEDI-linear.

Patrick Odagiu, Amish Gogia, Karina-Sanziana Stelea, Matthias Bonvin, Maximilian Herde, Siddhartha Mishra and Thea K. Aarrestad, *Affordable Symmetries for Ultrafast Jet Tagging*.
PLACEHOLDER: the arXiv reference, once the paper is out.

## Names in the paper and in the code

In the code each model is a row.
The row's name appears in its experiment configs (`configs/experiment/<data set>/<row>_<N>.yaml`), in its command catalogues and in the results tables.

| Paper                                                                                    | Code                                                                                                                                                                                                                               |
| ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DeepSets, MLP, JetFormer, Linformer, JEDI-linear (the five FPGA architectures)           | `deepsets`, `mlp`, `jetformer`, `linformer`, `jedi_linear`                                                                                                                                                                         |
| LorentzNet                                                                               | `lorentznet`                                                                                                                                                                                                                       |
| PELICAN, PELICAN<sub>Lorentz</sub>                                                       | `pelican`, `pelican_lorentz`                                                                                                                                                                                                       |
| L-GATr-slim, L-GATr-slim<sub>Lorentz</sub>                                               | `lgatr_slim`, `lgatr_slim_lorentz`                                                                                                                                                                                                 |
| LLoCa<sub>Lorentz</sub>, LLoCa<sub>z</sub>, LLoCa<sub>SO(2)</sub>, LLoCa<sub>SO(3)</sub> | `lloca_lorentz`, `lloca_z`, `lloca_so2`, `lloca_so3`                                                                                                                                                                               |
| Lifted vector neurons (LVN)                                                              | `vn`                                                                                                                                                                                                                               |
| LVN with the logarithmic pair branch (Sec. 6.3)                                          | `vn_pairs`: `vn` with `algorithm.pairs=true`                                                                                                                                                                                       |
| DeepSets + moments, JEDI-linear + moments, moments only MLP                              | `deepsets_moments`, `jedi_linear_moments`, `moments_only`                                                                                                                                                                          |
| MLP and BDT on the 53 jet-level observables                                              | `jet_level_all53`, `jet_level_bdt_all53`                                                                                                                                                                                           |
| MLP and BDT on the 52 without the jet η                                                  | `jet_level_noeta52`, `jet_level_bdt_noeta52`                                                                                                                                                                                       |
| Quantised LVN and JEDI-linear (Sec. 7)                                                   | `vn_hgq`, `jedi_linear_hgq`                                                                                                                                                                                                        |
| SO(2), SO(1,1), SO(3)                                                                    | `data.augmentation_scheme=so2`, `lorentz`, `so3`                                                                                                                                                                                   |
| Boosts in random directions (probed, not tabulated)                                      | `lorentz_iso`                                                                                                                                                                                                                      |
| Cartesian, cylindrical, cylindrical-relative                                             | `data.features='[px,py,pz,e]'`, `'[pt,eta,phi]'`, `'[pt,etarel,phirel]'`; in paths `px_py_pz_e`, `pt_eta_phi`, `pt_etarel_phirel`                                                                                                  |
| Baseline                                                                                 | `baseline`: `data.method=augmentation data.augmentation_scheme=none`                                                                                                                                                               |
| Aug. under group `g`                                                                     | `aug_<g>`: `data.method=augmentation data.augmentation_scheme=<g>`                                                                                                                                                                 |
| SCL under group `g`, its weight w                                                        | `symm_<g>`: `data.method=symm_loss data.augmentation_scheme=<g>`; `algorithm.symm_loss_weight`                                                                                                                                     |
| Full-axis setting (Sec. 7.1)                                                             | `data.full_axis=true`; the quantised LVN adds `algorithm.axis_offset=true algorithm.nbr_feats=5 data.features='[pt,eta,phi,etarel,phirel]' algorithm.quantisation.trained_words=true`, JEDI-linear `algorithm.inputs=standardised` |
| Trigger setting (Sec. 7.1)                                                               | the LVN's defaults; JEDI-linear `algorithm.inputs=words`                                                                                                                                                                           |
| Trained words (App. B)                                                                   | the full-axis setting without `data.full_axis`                                                                                                                                                                                     |
| Main run, fold i                                                                         | `fold=null`, `fold=<i>`                                                                                                                                                                                                            |

`ARCHITECTURES.md` describes how to add a model and how each port departs from its reference.

## Set-up

The code runs on Linux with an NVIDIA GPU, Python 3.11 or 3.12 and the CUDA 12.6 build of PyTorch, which both routes below take from the PyTorch index.
From the repository root, with Poetry 2.4.1, which wrote `poetry.lock`:

```bash
poetry install --no-root          # or: pip install -r requirements.txt
bash scripts/setup.sh
```

Run every command below inside that environment (`poetry run <command>`, or activate it first).
`requirements.txt` pins the packages of `poetry.lock` without its `dev` and `hgq` groups.
`scripts/setup.sh` creates `data/`, `logs/` and `results/` and writes `.env`, which the entry points read.
To keep these three directories on another file system, set `RES_DIR` in `.env` and run `bash scripts/symbolink.sh`, which replaces them with links (it asks before deleting a non-empty one).
Do this before the first training: the checkpoint manifests record absolute paths, so moving `logs/` afterwards breaks the evaluation.

The quantised rows `vn_hgq` and `jedi_linear_hgq` need the optional group `hgq` (Keras 3 on JAX, HGQ2 and alkaid): `poetry install --no-root --with hgq`.
The synthesis script `scripts/synthesis/synthesise_vn.py` runs in that environment or in one built from `scripts/synthesis/requirements.txt`.
It also needs Verilator 5.048 or later for the co-simulation and AMD Vivado with a licence for the VU13P (the paper used Vivado 2025.2).

## Data

The hls4ml LHC jet data set ([Zenodo 3602260](https://doi.org/10.5281/zenodo.3602260)) is read from its Hugging Face copy [`fastmachinelearning/hls4ml_lhc_jets_150p`](https://huggingface.co/datasets/fastmachinelearning/hls4ml_lhc_jets_150p), which ships its own loader code.
The first run downloads it into `HF_HUB_CACHE`, set in `.env`, at the revision that `data.revision` pins in `configs/data/hls4ml.yaml`; the loader then caches the jets of each N under `data/hf/nconst_<N>/`.

The top-quark tagging reference set ([Zenodo 2603256](https://doi.org/10.5281/zenodo.2603256)) is downloaded on first use into `data/top_tagging/raw/`, checked against the record's md5 sums and converted once per N into `data/top_tagging/nconst_<N>/`.

## Training, evaluation and search

`src/train.py` trains one model and `src/eval.py` tests it.
Both take an experiment config, `experiment=hls4ml/<row>_<N>` with N = 16, 50 or 150 (150 alone for the jet-level rows) or `experiment=top_tagging/<row>_100`.
Three overrides select what is trained (see the table above): `data.method` and `data.augmentation_scheme` give the regime, and `data.features` gives the input representation of the five FPGA architectures.
The paper runs every other row in the baseline alone, on the columns the row is built for.
On top tagging, the LorentzNet, PELICAN, L-GATr-slim and LLoCa experiments hold the published training recipes.

```bash
python src/train.py experiment=hls4ml/deepsets_16 \
    data.method=symm_loss data.augmentation_scheme=so2 data.features='[pt,etarel,phirel]' \
    hydra.run.dir=logs/train/example/deepsets_16_symm_so2
python src/eval.py experiment=hls4ml/deepsets_16 \
    data.method=symm_loss data.augmentation_scheme=so2 data.features='[pt,etarel,phirel]' \
    checkpoint_manifest_path=logs/train/example/deepsets_16_symm_so2 \
    hydra.run.dir=logs/eval/example/deepsets_16_symm_so2
```

Training writes its checkpoints and `checkpoint_manifest.json` to its run directory.
The experiment configs hold starting points; the tuned values of the paper are in the catalogues.
The evaluation builds the model from its config, so it repeats every override of the training.
`ckpt_path=<file>` tests one checkpoint in place of a manifest.

By default a run trains on the record's own split: this is the main run.
`fold=<i>` (1 to 5) trains instead on fold i of the pooled training and validation jets.
`scripts/experiments/submit_train.sh --folds 5` trains the main run and then the five folds, in `<run dir>/fold_<i>/`.
Given `<run dir>`, the evaluation tests all six checkpoints and writes one results row, the mean over the five folds.

Each evaluation appends its row to `results/<label>/results_table_<method>.csv`.
`<label>` joins the feature names (`pt_etarel_phirel`), and `<method>` is `baseline`, `augmentation` or `symm_loss`: one table for the baseline, one for the three augmentation regimes and one for the three SCL regimes.
The symmetry-embedded rows, `vn` among them, and the moment rows write to `results/embedded/`, the jet-level rows to `results/jet_level/` and the quantised rows to `results/quantised/`.
Top tagging uses the same layout under `results/top_tagging/`.
The per-jet logits of every tested checkpoint go to `<eval run dir>/outputs/`.
`notebooks/inputs/results/INDEX.md` describes the columns.

A hyperparameter search runs Optuna through `-m hparams_search=<data set>/<row>_optuna`, or `<row>_scl_optuna` under the SCL, which adds `algorithm.symm_loss_weight`:

```bash
mkdir -p logs/optuna/example
python src/train.py -m experiment=hls4ml/deepsets_16 hparams_search=hls4ml/deepsets_scl_optuna \
    data.method=symm_loss data.augmentation_scheme=so2 \
    data.n_folds=1 callbacks=search logger=none trainer.max_epochs=50 \
    hydra.sweeper.storage="'sqlite:///logs/optuna/example/deepsets.db?timeout=600'"
```

The search config names the study after N and the regime, and keeps it in `logs/optuna/<data set>/<row>.db`.
A search on another feature set names a database of its own through `hydra.sweeper.storage`, as the catalogues do.
The example keeps its study apart, in a database of its own.
The top-tagging studies start from the hls4ml optimum at N = 150: run `scripts/experiments/enqueue_hls4ml_optima.py` once per feature set (`--features`) before the search, and it enqueues that optimum as the first trial of each study.
`scripts/experiments/make_train_catalogues.py` then writes the best of the first 200 completed trials of each study (100 on top tagging) into the train and eval catalogues.
Both scripts read the study databases under `logs/optuna/`, which are not part of the repository; the enqueue needs the hls4ml studies at N = 150, so those searches run first.
Without a study, a block carries no hyperparameter override, so the experiment config's values apply, and its header says so.

The search, training and evaluation commands behind the paper are kept as commented-out blocks in catalogues under `scripts/experiments/`.
The submitters in that directory run them; `scripts/README.md` describes both.
For example, to train the main run and the five folds of the DeepSets baseline at N = 16 on the Cartesian set, and then to evaluate them:

```bash
bash scripts/experiments/submit_train.sh --only nconst16_baseline --folds 5 --gpus 0 \
    scripts/experiments/hls4ml/px_py_pz_e/rundeepsets_train.sh
bash scripts/experiments/submit_eval.sh --only nconst16_baseline --gpu 0 \
    scripts/experiments/hls4ml/px_py_pz_e/rundeepsets_eval.sh
```

## Quantised designs and synthesis

The FPGA designs of Sec. 7 and App. D are made in five steps.
Their commands are in `scripts/experiments/hls4ml/run{vn,jedi_linear}_hgq_{train,eval}.sh` and `scripts/synthesis/runsynthesis.sh`; those of App. B are in `scripts/experiments/top_tagging/quantised/`.
The blocks of one row and N share one `--only` label, so select them by index, `--only <index>`.

1. **Train.**
   Blocks 16, 22 and 29 to 32 of `runvn_hgq_train.sh` train the floating-point one-block LVNs, and blocks 48 to 53 fine-tune them quantisation-aware.
   Blocks 1, 2 and 5 to 8 of `runjedi_linear_hgq_train.sh` train JEDI-linear from scratch.
   The float blocks and the JEDI-linear blocks run with `--folds 5`.
   Each fold of a fine-tune is launched on its own, so that it starts from the same fold of its float run: add `fold=<i> data.n_folds=5 hydra.run.dir=<run dir>/fold_<i> algorithm.init_from=<float run>/fold_<i>/checkpoints/epoch_<k>.ckpt` to the block's command.
   That checkpoint is the one `<float run>/fold_<i>/checkpoint_manifest.json` names; a run directory as `init_from` is read for its main run alone.
   The quantised blocks keep a checkpoint every epoch.
2. **Pick a checkpoint**, for the main run and for each fold (commands below).
   `quantised_picks.py candidates` lists the epochs to evaluate.
   Each is evaluated on the validation jets of its own training.
   `quantised_picks.py front` lists those on the Pareto front of that accuracy against the EBOPs, `synthesise_vn.py --estimate-only` estimates their hardware, and `quantised_picks.py pick-hw` writes the manifest of the most accurate epoch under 100 ns.
   To pick the epoch nearest a target EBOPs instead, as App. D does for JEDI-linear, use `quantised_picks.py pick <run dir> <evaluations> <EBOPs> <picks dir>`.
3. **Evaluate.**
   Blocks 44 to 49 of `runvn_hgq_eval.sh` and blocks 1, 2 and 7 to 16 of `runjedi_linear_hgq_eval.sh` test the picks on the test jets.
   Each exports the design to `outputs/main_hgq/`, beside its logits in `outputs/main.npz`.
   A quantised evaluation runs Keras on the CPU (`algorithm.jax_platform=cpu`), where it reproduces the fixed-point arithmetic exactly.
4. **Synthesise.**
   Each block of `scripts/synthesis/runsynthesis.sh` compiles one export with alkaid, checks its emulation against the logits, co-simulates it with Verilator and implements it with Vivado.
   It appends one row to `logs/synthesis/<design>/synthesis.csv`.
   No submitter parses this file: copy its blocks.
5. **Tabulate.**
   `python3 scripts/analysis/fpga_tables.py <out dir>` reads the design list `scripts/analysis/fpga_designs.csv`, the evaluations and the synthesis rows.
   It writes `comparison_n{16,50,150}.csv`, `comparison_top_tagging_n100.csv` and `vivado_final.csv`.

The commands of step 2, for one run directory (`<main run dir>` or `<main run dir>/fold_<i>`), with `<evaluations>` a directory of your choice:

```bash
python3 scripts/experiments/quantised_picks.py candidates <run dir>
# for each candidate epoch k, with the overrides of the run's evaluation block but its checkpoint_manifest_path:
python3 src/eval.py <overrides> ckpt_path=<run dir>/checkpoints/epoch_<k>.ckpt \
    data.test_split=validation fold=<i or null> algorithm.jax_platform=cpu \
    hydra.run.dir=<evaluations>/epoch_<k>
python3 scripts/experiments/quantised_picks.py front <run dir> <evaluations>
# for each epoch k on the front:
python3 scripts/synthesis/synthesise_vn.py --estimate-only \
    --latency-cutoff 4.2 --clock-uncertainty 0.02 --ternary aware \
    --export-dir <evaluations>/epoch_<k>/outputs/main_hgq --out <evaluations>/epoch_<k>
python3 scripts/experiments/quantised_picks.py pick-hw <run dir> <evaluations> 100 \
    <main run dir>/picks/best100ns
```

`epoch_<k>` is spelt as in the checkpoint's file name, such as `epoch_007`.
The three options of the estimate are those of the synthesis, so that the estimate and the build agree.
The evaluation blocks read the picks from `picks/best100ns` or, for an EBOPs target, `picks/target<EBOPs>`.
Block 50 of `runvn_hgq_eval.sh` reads `picks/best95ns`, which the last command writes with 95 in place of 100.

## Reproducing the paper

The measured numbers behind the paper's figures and tables are released in `notebooks/inputs/results/`, which `INDEX.md` and `fpga/PROVENANCE.md` there describe.
The table gives, for each display item, the catalogues of its runs, the released results behind it and what makes it (see `notebooks/README.md`).
Paths in the Commands column are relative to `scripts/experiments/`, those in the Results column to `notebooks/inputs/results/` and those in the Made-by column to `notebooks/`, unless they start at the repository root.

| Item        | Commands                                                                                              | Results                                                                   | Made by                    |
| ----------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | -------------------------- |
| Fig. 1      | none                                                                                                  | `notebooks/inputs/fig1/jet212656/`                                        | `fig1/`, assembled by hand |
| Fig. 2      | none                                                                                                  | `notebooks/inputs/fig1/jet212656/`                                        | `fig2/`, assembled by hand |
| Tab. 1      | `hls4ml/run<row>_{train,eval}.sh` of the symmetry-embedded rows and `jet_level_bdt_all53`             | `embedded/`, `jet_level/`                                                 | `tables/make_tables.wls`   |
| Fig. 3      | `hls4ml/<label>/`                                                                                     | `<label>/`                                                                | `section5.nb`              |
| Fig. 4      | `hls4ml/pt_etarel_phirel/`; `hls4ml/` of the symmetry-embedded and moment rows and `jet_level_all53`  | `pt_etarel_phirel/`, `embedded/`, `jet_level/`                            | `section5.nb`              |
| Fig. 5      | none                                                                                                  | none                                                                      | drawn by hand              |
| Tab. 2      | `hls4ml/pt_etarel_phirel/run{deepsets,jedi_linear}_*`; `hls4ml/` of the moment rows and `vn`          | `pt_etarel_phirel/`, `embedded/`                                          | `tables/make_tables.wls`   |
| Tab. 3      | `hls4ml/run{vn,jedi_linear}_hgq_*`, `scripts/synthesis/runsynthesis.sh`                               | `fpga/comparison_n{16,50,150}.csv`                                        | `tables/make_tables.wls`   |
| Tab. 4      | as Tabs 1 and 2, and `hls4ml/runjet_level_*`                                                          | `embedded/`, `pt_etarel_phirel/`, `jet_level/`                            | `tables/make_tables.wls`   |
| Tabs 5 to 8 | `hls4ml/<label>/`                                                                                     | `<label>/`                                                                | `tables/make_tables.wls`   |
| Tab. 9      | `hls4ml/` of the symmetry-embedded and moment rows                                                    | `embedded/`                                                               | `tables/make_tables.wls`   |
| Tab. 10     | `top_tagging/run<row>_*`                                                                              | `top_tagging/literature_figures.csv`, `top_tagging/published.csv`         | `tables/make_tables.wls`   |
| Tab. 11     | `top_tagging/<label>/`                                                                                | `top_tagging/<label>/`, `top_tagging/literature_figures.csv`              | `tables/make_tables.wls`   |
| Tab. 12     | `top_tagging/quantised/`, `scripts/synthesis/runsynthesis.sh`                                         | `fpga/comparison_top_tagging_n100.csv`                                    | `tables/make_tables.wls`   |
| Tab. 13     | `hls4ml/pt_etarel_phirel/`; `hls4ml/` of the symmetry-embedded and moment rows and the jet-level MLPs | `params.csv`, `pt_etarel_phirel/`, `embedded/`, `jet_level/`              | `tables/make_tables.wls`   |
| Tab. 14     | `configs/hparams_search/hls4ml/`                                                                      | none                                                                      | the paper's source         |
| Tab. 15     | `hls4ml/runjedi_linear_hgq_*`, `scripts/synthesis/runsynthesis.sh`                                    | `fpga/comparison_n{16,50,150}.csv`                                        | `tables/make_tables.wls`   |
| Tab. 16     | as Tab. 3                                                                                             | `fpga/comparison_n{16,50,150}.csv`                                        | `tables/make_tables.wls`   |
| Tab. 17     | `hls4ml/runvn_hgq_{train,eval}.sh`, blocks 1 and 5 to 15                                              | `quantised/results_table_baseline.csv`, `fpga/history/vivado_history.csv` | `tables/make_tables.wls`   |
| Tab. 18     | none                                                                                                  | `compute_usage.csv`                                                       | the paper's source         |

The released files are written by these scripts:

| Released file                                    | Written by                                                        |
| ------------------------------------------------ | ----------------------------------------------------------------- |
| the results tables                               | `src/eval.py`                                                     |
| `fpga/comparison_*.csv`, `fpga/vivado_final.csv` | `scripts/analysis/fpga_tables.py`                                 |
| `top_tagging/literature_figures.csv`             | `scripts/analysis/top_tagging_summary.py --csv`                   |
| `params.csv`                                     | `scripts/analysis/collect_params.py` (the rows of the cost table) |
| `fpga/input_words.csv`                           | `scripts/analysis/input_words.py`                                 |

The released results tables are copies of those under `results/`.
Three are cut to the rows the paper uses: `quantised/results_table_baseline.csv` keeps the six of the latency ablation, `params.csv` those of the cost table, without `mlflow_run_id`, and `top_tagging/params.csv` that of PELICAN.

Most numbers quoted in the text alone are read off these files or computed from them; `notebooks/section5.nb` shows those of Secs 5.1 and 5.4.
Three sets have commands of their own:

- the counts of Secs 5.2 and 5.3, which `notebooks/section5_readings.wls` prints;
- the float32 evaluations of Secs 4.2 and 5.1, in `scripts/experiments/hls4ml/runfp32_eval.sh`;
- the pair branch of Sec. 6.3, in `scripts/experiments/hls4ml/runvn_pairs_{train,eval}.sh`, with its rows in `vn_pairs/`.

Some released files are stored records: no command in the tree writes them again.

- `fpga/history/vivado_history.csv` holds further Vivado builds: the latency ablation, the 2 ns comparison and four other later checkpoints at N = 150. Only its two JEDI-linear builds at 2 ns have blocks in `scripts/synthesis/runsynthesis.sh`.
- The rows of the later N = 150 checkpoint in `fpga/comparison_n150.csv` and `fpga/vivado_final.csv` have lost their evaluation and synthesis outputs. Their commands are recorded: block 50 of `scripts/experiments/hls4ml/runvn_hgq_eval.sh` and the block `n150_vn_fullaxis_trainedwords_best95ns` of `runsynthesis.sh`.
- `fpga/fronts/`, `fpga/axis_floats.csv`, `top_tagging/params.csv`, `top_tagging/search_edges.txt` and `compute_usage.csv` were derived from the runs by scripts that are not in the tree.
- `fpga/jedi_published.csv` is read off JEDI-linear's result reports, and `top_tagging/published.csv` off the papers it names.

No script enqueues the first trials of the two one-block LVN searches on top tagging; the header of their catalogue names them.
The run directories under `logs/`, with the checkpoints and the per-jet outputs, are not part of the repository.

## Licence

The code is released under the MIT licence (`LICENSE`).
`notebooks/fig1/cylinder_template.tex` is adapted from a TikZ.net figure under CC BY-SA 4.0, as its header says.
The data sets are distributed separately under their own licences.
