import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch
from optuna.distributions import CategoricalDistribution
from optuna.trial import TrialState, create_trial

from src.callbacks.invariance import clean_metrics
from src.symmetry import key
from tests.conftest import (
    BASELINE_ONLY,
    CPU_ROWS,
    EMBEDDED,
    FOUR_MOMENTUM,
    JET_LEVEL,
    MODELS,
    QUANTISED,
    ROOT,
    TOP_TAGGING,
    TOP_TAGGING_NCONSTITUENTS,
    TOP_TAGGING_RECIPES,
    load_script,
)

generator = load_script("scripts/experiments/make_train_catalogues.py")
status = load_script("scripts/experiments/sweep_status.py")
enqueuer = load_script("scripts/experiments/enqueue_hls4ml_optima.py")
LIB = ROOT / "scripts" / "experiments" / "lib.sh"
# Relative to the repository root, as the submitters take them: the hls4ml grid rows'
# catalogues on the default feature set, and the replica's root.
HLS4ML_GRID = "scripts/experiments/hls4ml/px_py_pz_e"
TOP_TAGGING_ROOT = "scripts/experiments/top_tagging"
STUDY = "mlp_nconst16_augmentation_none"
# Each completed trial carries its own value as its one parameter, so that a test sees
# whose parameters came back.
VALUES = CategoricalDistribution((0.5, 0.8, 0.9))
# The five grid rows, whose top-tagging searches cover every regime and two more feature
# sets, each in a directory of its own under the value it sets data.features to.
TOP_TAGGING_GRID = sorted(set(TOP_TAGGING) & (set(MODELS) - set(EMBEDDED)))
TOP_TAGGING_FEATURES = {"pt_eta_phi": "[pt,eta,phi]", "px_py_pz_e": "[px,py,pz,e]"}


def _blocks(catalogue: Path) -> list[dict[str, str]]:
    # lib.sh's own parser, not a second implementation of it here, so that the two
    # cannot disagree about what a block is; each block becomes its overrides.
    script = f'. "{LIB}"; extract_cmds "$1"'
    found = subprocess.run(
        ["bash", "-c", script, "_", str(catalogue)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in found.stdout.splitlines() if line.strip()]
    return [
        dict(t.split("=", 1) for t in shlex.split(line) if "=" in t) for line in lines
    ]


def _variant(block: dict[str, str]) -> str:
    method, scheme = block["data.method"], block["data.augmentation_scheme"]
    if (method, scheme) == ("augmentation", "none"):
        return "baseline"
    return f"{'aug' if method == 'augmentation' else 'symm'}_{scheme}"


def test_the_generator_names_the_rows_the_tests_do() -> None:
    # The generator keeps lists of its own, since it runs without the test suite; a row
    # added to one side and not the other would otherwise go unnoticed.
    assert tuple(generator.MODELS) == MODELS
    assert generator.EMBEDDED == set(EMBEDDED)
    assert generator.BASELINE_ONLY == set(BASELINE_ONLY)
    assert tuple(generator.JET_LEVEL) == JET_LEVEL
    assert generator.CPU_ROWS == set(CPU_ROWS)
    assert tuple(generator.QUANTISED) == QUANTISED
    assert tuple(generator.TOP_TAGGING) == TOP_TAGGING
    assert tuple(generator.TOP_TAGGING_RECIPES) == TOP_TAGGING_RECIPES
    assert tuple(generator.TOP_TAGGING_NCONSTITUENTS) == TOP_TAGGING_NCONSTITUENTS
    assert generator.DEFAULT_LABEL["hls4ml"] == "_".join(FOUR_MOMENTUM)
    assert status.DEFAULT_LABEL == generator.DEFAULT_LABEL


@pytest.mark.parametrize("features", [None, ("pt", "eta", "phi")])
def test_every_generated_block_parses_back_through_lib_sh(
    features: tuple[str, ...] | None, tmp_path: Path
) -> None:
    # No study database: every block keeps its experiment config's hyperparameters, and
    # the render depends on nothing outside the repository. A feature set has no
    # catalogue of the embedded, jet-level or quantised rows.
    dbs, out = tmp_path / "optuna", tmp_path / "catalogues"
    dbs.mkdir()
    generator._generate(dbs, out, ROOT, generator.Layout(features=features), False)
    label = f"{'_'.join(features)}/" if features else ""
    grid_rows = set(MODELS) - set(EMBEDDED)
    rows = grid_rows if features else {*MODELS, *JET_LEVEL}
    # The grid rows' catalogues go under their feature set's directory, the default
    # set's included, and those of the rows that pin their columns at the root, while
    # the run directories keep the default set at the root of logs/.
    labelled = out / "_".join(features or FOUR_MOMENTUM)
    home = {row: labelled if row in grid_rows else out for row in rows}

    assert sorted(out.rglob("*.sh")) == sorted(
        home[row] / f"run{row}_{task}.sh" for row in rows for task in ("train", "eval")
    )
    assert (labelled / "runmlp_train.sh").is_file()
    assert (out / "runlorentznet_train.sh").is_file() == (features is None)
    for row in rows:
        train, evaluate = (
            _blocks(home[row] / f"run{row}_{task}.sh") for task in ("train", "eval")
        )
        grid = generator.NCONSTITUENTS_OF[row]
        assert (
            len(train) == len(evaluate) == len(grid) * len(generator.VARIANTS_OF[row])
        )
        for trained, evaluated in zip(train, evaluate):
            n = int(trained["experiment"].removeprefix(f"hls4ml/{row}_"))
            cell = f"{label}{row}/nconst{n}/{_variant(trained)}"
            assert n in grid
            assert trained["hydra.run.dir"] == f"logs/train/hls4ml/{cell}"
            assert evaluated["hydra.run.dir"] == f"logs/eval/hls4ml/{cell}"
            assert evaluated["checkpoint_manifest_path"] == trained["hydra.run.dir"]
            assert evaluated["results_table.invariance_metric"] == "tv"
            for block in (trained, evaluated):
                assert block.get("data.features") == (
                    "[pt,eta,phi]" if features else None
                )
                # The submitters' --gpu and --gpus rewrite trainer.devices alone.
                device = ("cpu", None) if row in CPU_ROWS else ("gpu", "[0]")
                assert (block["trainer"], block.get("trainer.devices")) == device


def _study(db: Path, rows: list[float | TrialState], name: str = STUDY) -> Path:
    # A float is a completed trial with that value; a RUNNING row is left open through
    # ask(), as a killed driver leaves one.
    study = optuna.create_study(
        study_name=name, storage=f"sqlite:///{db}", direction="maximize"
    )
    for row in rows:
        if row == TrialState.RUNNING:
            study.ask()
        elif row == TrialState.FAIL:
            study.add_trial(create_trial(state=TrialState.FAIL))
        else:
            trial = create_trial(
                params={"x": row}, distributions={"x": VALUES}, value=row
            )
            study.add_trial(trial)
    return db


def test_best_trial_keeps_to_the_first_200_completed_trials(tmp_path: Path) -> None:
    # The overall best, 0.9, is trial 230, past the budget; within it 0.8 is shared by
    # trials 120 and 150, and the earlier one wins.
    peaks = {120: 0.8, 150: 0.8, 230: 0.9}
    tied = _study(tmp_path / "tied.db", [peaks.get(n, 0.5) for n in range(250)])
    # A FAIL and an open RUNNING row before every 50th completed trial put the 200th
    # completed trial at number 207 and the 201st at 210; counting every row would end
    # the window at number 199, where no trial beats 0.5.
    rows = []
    for k in range(201):
        rows += [TrialState.FAIL, TrialState.RUNNING] if k % 50 == 0 else []
        rows.append({199: 0.8, 200: 0.9}.get(k, 0.5))
    padded = _study(tmp_path / "padded.db", rows)
    empty = _study(tmp_path / "empty.db", [TrialState.FAIL, TrialState.RUNNING])

    assert generator.best_trial(tied, STUDY) == (120, 0.8, {"x": "0.8"})
    assert generator.best_trial(padded, STUDY) == (207, 0.8, {"x": "0.8"})
    assert generator.best_trial(empty, STUDY) is None
    assert generator.best_trial(empty, "absent") is None


def _top_tagging_blocks(home: Path, row: str, logs: str) -> list[dict[str, str]]:
    # A grid row runs the seven regimes and every other row the baseline alone, at
    # N = 100 under logs/<task>/<logs>/; each eval block repeats its training block's
    # overrides and reads that block's run directory, and that of pelican_lorentz runs
    # in full float32. Returns the training blocks.
    train, evaluate = (
        _blocks(home / f"run{row}_{task}.sh") for task in ("train", "eval")
    )
    variants = [variant for variant, _, _ in generator.VARIANTS]
    regimes = variants if row in TOP_TAGGING_GRID else variants[:1]
    fp32 = {"extras.matmul_precision": "highest"} if row == "pelican_lorentz" else {}
    assert [_variant(block) for block in train] == regimes
    for trained, evaluated, regime in zip(train, evaluate, regimes, strict=True):
        cell = f"{logs}/{row}/nconst100/{regime}"
        assert trained["experiment"] == f"top_tagging/{row}_100"
        assert trained["hydra.run.dir"] == f"logs/train/{cell}"
        assert evaluated == trained | fp32 | {
            "checkpoint_manifest_path": f"logs/train/{cell}",
            "results_table.invariance_metric": "tv",
            "hydra.run.dir": f"logs/eval/{cell}",
        }
    return train


def test_the_top_tagging_layout_keeps_to_its_own_trees(tmp_path: Path) -> None:
    # The MLP's study holds its best, 0.9, at trial 110, past the budget of 100, within
    # which 0.8 at trial 30 wins. Beside it in the database sits a better study under
    # the hls4ml name, which the replica must not read.
    dbs, out = tmp_path / "optuna", tmp_path / "catalogues"
    dbs.mkdir()
    study = "top_tagging_mlp_nconst100_augmentation_none"
    _study(dbs / "mlp.db", [{30: 0.8, 110: 0.9}.get(n, 0.5) for n in range(120)], study)
    _study(dbs / "mlp.db", [0.9], "mlp_nconst100_augmentation_none")
    layout = generator.Layout(dataset="top_tagging")
    generator._generate(dbs, out, ROOT, layout, False)
    tasks = ("train", "eval")
    # The experiments of the grid rows set [pt, etarel, phirel], the directory of their
    # catalogues; the other rows' catalogues sit at the root.
    labelled = out / "pt_etarel_phirel"
    home = {row: labelled if row in TOP_TAGGING_GRID else out for row in TOP_TAGGING}

    assert sorted(out.rglob("*.sh")) == sorted(
        home[row] / f"run{row}_{task}.sh" for row in TOP_TAGGING for task in tasks
    )
    for row in TOP_TAGGING:
        paths = [home[row] / f"run{row}_{task}.sh" for task in tasks]
        trained = _top_tagging_blocks(home[row], row, "top_tagging")
        assert not any("data.features" in block for block in trained)
        assert not any("hls4ml" in path.read_text() for path in paths)
        recipe = "# published top-tagging recipe" in paths[0].read_text()
        assert recipe == (row in TOP_TAGGING_RECIPES)
    mlp = labelled / "runmlp_train.sh"
    assert f"# best trial 30 of {study}, val/acc_best=0.800000" in mlp.read_text()
    assert _blocks(mlp)[0]["x"] == "0.8"


@pytest.mark.parametrize("label", sorted(TOP_TAGGING_FEATURES))
def test_a_top_tagging_feature_set_has_catalogues_of_the_grid_rows_alone(
    label: str, tmp_path: Path
) -> None:
    # The MLP's SO(3) SCL study on this set holds its best, 0.8, at trial 1; the default
    # set's study of the same name, a directory up, holds 0.9, which this set's blocks
    # must not read.
    dbs, out = tmp_path / "optuna", tmp_path / "catalogues"
    (dbs / label).mkdir(parents=True)
    study = "top_tagging_mlp_nconst100_symm_loss_so3"
    _study(dbs / label / "mlp.db", [0.5, 0.8], study)
    _study(dbs / "mlp.db", [0.9], study)
    layout = generator.Layout(features=tuple(label.split("_")), dataset="top_tagging")
    generator._generate(dbs / label, out, ROOT, layout, False)
    mlp = out / label / "runmlp_train.sh"
    symm_so3 = _blocks(mlp)[5]

    assert sorted(out.rglob("*.sh")) == sorted(
        out / label / f"run{row}_{task}.sh"
        for row in TOP_TAGGING_GRID
        for task in ("train", "eval")
    )
    for row in TOP_TAGGING_GRID:
        trained = _top_tagging_blocks(out / label, row, f"top_tagging/{label}")
        features = {block["data.features"] for block in trained}
        assert features == {TOP_TAGGING_FEATURES[label]}
    assert f"studies from logs/optuna/top_tagging/{label}/" in mlp.read_text()
    assert f"# best trial 1 of {study}, val/acc_best=0.800000" in mlp.read_text()
    assert _variant(symm_so3) == "symm_so3" and symm_so3["x"] == "0.8"
    root = Path("logs/optuna/top_tagging")
    assert generator._default(None, root, layout) == root / label


@pytest.mark.parametrize("dataset", generator.DATASETS)
def test_naming_the_default_feature_set_keeps_the_default_trees(
    dataset: str, tmp_path: Path
) -> None:
    # Named, the default set writes the grid rows' catalogues of the plain layout: no
    # data.features, and studies and runs at the root of the data set's trees, where
    # its searches put them.
    dbs, named, plain = (tmp_path / name for name in ("optuna", "named", "plain"))
    dbs.mkdir()
    default = generator.DEFAULT_LABEL[dataset]
    for out, features in ((named, tuple(default.split("_"))), (plain, None)):
        layout = generator.Layout(features=features, dataset=dataset)
        generator._generate(dbs, out, ROOT, layout, False)
    grid = set(MODELS) - set(EMBEDDED)
    written = sorted(named.rglob("*.sh"))

    assert written == sorted(
        named / default / f"run{row}_{task}.sh"
        for row in grid
        for task in ("train", "eval")
    )
    for path in written:
        assert path.read_text() == (plain / path.relative_to(named)).read_text()


@pytest.mark.parametrize(
    "dataset, experiment",
    [
        ("hls4ml", "hls4ml/pelican_50"),
        ("top_tagging", "top_tagging/pelican_lorentz_100"),
    ],
)
def test_the_ill_conditioned_pelican_checkpoints_evaluate_in_float32(
    dataset: str, experiment: str, tmp_path: Path
) -> None:
    # Under TF32 their outputs depend on the matrix-product kernel; no other block of
    # the data set, training or evaluation, sets the precision on its command line.
    dbs, out = tmp_path / "optuna", tmp_path / "catalogues"
    dbs.mkdir()
    generator._generate(dbs, out, ROOT, generator.Layout(dataset=dataset), False)
    found = {
        (path.name, block["experiment"], block["extras.matmul_precision"])
        for path in out.rglob("*.sh")
        for block in _blocks(path)
        if "extras.matmul_precision" in block
    }
    row = experiment.split("/")[1].rsplit("_", 1)[0]

    assert found == {(f"run{row}_eval.sh", experiment, "highest")}


def test_each_top_tagging_study_starts_from_its_hls4ml_study_at_150() -> None:
    # The replica's default set, [pt, etarel, phirel], is a labelled set on hls4ml, and
    # hls4ml's default, [px, py, pz, e], a labelled set of the replica; the rows that
    # pin their columns keep to both roots. 109 studies, one per search block.
    homes = {
        None: ("top_tagging", "hls4ml/pt_etarel_phirel"),
        "px,py,pz,e": ("top_tagging/px_py_pz_e", "hls4ml"),
        "pt,eta,phi": ("top_tagging/pt_eta_phi", "hls4ml/pt_eta_phi"),
    }
    found, grid = [], {}
    for spec, home in homes.items():
        layout = generator.Layout(generator._features(spec), "top_tagging")
        pairs = list(enqueuer.pairs(Path(), layout))
        found += pairs
        grid[spec] = {
            (t.parent, s.parent) for t, _, s, _ in pairs if t.stem not in EMBEDDED
        }
    pinned = {(t.parent, s.parent) for t, _, s, _ in found if t.stem in EMBEDDED}

    assert grid == {spec: {tuple(map(Path, home))} for spec, home in homes.items()}
    assert pinned == {(Path("top_tagging"), Path("hls4ml"))}
    assert len(found) == 109
    for target, study, source, origin in found:
        assert target.name == source.name
        assert study == f"top_tagging_{origin}".replace("nconst150", "nconst100")


def test_the_hls4ml_optimum_is_enqueued_once_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    # Each hls4ml study holds its best, 0.9, at trial 1. The dry run writes nothing; the
    # first run enqueues that trial's parameters with the values the space holds, and
    # the second leaves every study as it found it.
    layout = generator.Layout(("pt", "eta", "phi"), "top_tagging")
    pairs = list(enqueuer.pairs(tmp_path, layout))
    for _, _, source, origin in pairs:
        source.parent.mkdir(parents=True, exist_ok=True)
        _study(source, [0.5, 0.9, 0.8], origin)
    args = ["--root", str(tmp_path), "--features", "pt,eta,phi"]
    enqueuer.main([*args, "--dry-run"])
    planned = capsys.readouterr().out.splitlines()
    written = (tmp_path / "top_tagging").exists()
    enqueuer.main(args)
    capsys.readouterr()
    enqueuer.main(args)
    again = capsys.readouterr().out.splitlines()
    studies = [
        optuna.load_study(study_name=study, storage=f"sqlite:///{target}")
        for target, study, _, _ in pairs
    ]

    assert not written and len(planned) == len(again) == len(pairs) == 35
    assert all(" <- trial 1 of " in line for line in planned)
    assert all(line.endswith("left alone") for line in again)
    for study in studies:
        (trial,) = study.trials
        assert trial.state == TrialState.WAITING
        assert trial.system_attrs["fixed_params"] == {"x": 0.9}
    assert studies[0].ask().suggest_categorical("x", VALUES.choices) == 0.9


def _submit(script: str, *args: str) -> subprocess.CompletedProcess:
    # From the repository root, which the submitters require; --dry-run needs neither
    # the env nor the data.
    command = ["bash", f"scripts/experiments/{script}", "--dry-run", *args]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize(
    "script, catalogue",
    [
        ("submit_train.sh", "runmlp_train.sh"),
        ("submit_eval.sh", "runmlp_eval.sh"),
        ("submit_search.sh", "runmlp_search.sh"),
    ],
)
def test_the_submitters_select_blocks_by_index_and_label(
    script: str, catalogue: str
) -> None:
    # An all-digit selector is an index alone: '1' must not match nconst16 as well.
    selection = ("--only", "1,nconst150_symm_so2", "--gpu", "2")
    found = _submit(script, *selection, f"{HLS4ML_GRID}/{catalogue}", "seed=7")

    commands = [line for line in found.stdout.splitlines() if line.startswith("[")]
    assert found.returncode == 0, found.stderr
    assert [line.split("]")[0] for line in commands] == ["[1/21", "[19/21"]
    assert all(
        "trainer.devices=[2]" in line and line.endswith(" seed=7") for line in commands
    )


@pytest.mark.parametrize("dataset", ["hls4ml", "top_tagging"])
def test_submit_search_refuses_a_feature_block_without_its_own_storage(
    dataset: str, tmp_path: Path
) -> None:
    # The study name ignores the feature set, so its trials would join the default
    # set's study of the same name.
    source = ROOT / f"scripts/experiments/{dataset}/pt_eta_phi/runmlp_search.sh"
    text = source.read_text()
    catalogue = tmp_path / "runmlp_search.sh"
    lines = [line for line in text.splitlines() if "hydra.sweeper.storage" not in line]
    catalogue.write_text("\n".join(lines))

    found = _submit("submit_search.sh", "--only", "1", str(catalogue))

    assert found.returncode == 2 and "no hydra.sweeper.storage" in found.stderr
    assert f"logs/optuna/{dataset}/<label>/" in found.stderr
    assert not any(line.startswith("[") for line in found.stdout.splitlines())


def test_submit_train_lays_the_folds_out_under_the_main_run() -> None:
    folds = ("--only", "1", "--folds", "2", "--gpus", "0,MIG-x")
    found = _submit("submit_train.sh", *folds, f"{HLS4ML_GRID}/runmlp_train.sh")

    processes = [
        line.split(": ", 1)
        for line in found.stdout.splitlines()
        if line.startswith("[1/21]")
    ]
    base = "logs/train/hls4ml/mlp/nconst16/baseline"
    assert [label for label, _ in processes] == [
        "[1/21] main",
        "[1/21] fold_1",
        "[1/21] fold_2",
    ]
    (_, main), (_, fold_1), (_, fold_2) = processes
    assert main.endswith(" data.n_folds=1") and "trainer.devices=[0]" in main
    # A UUID of --gpus goes into CUDA_VISIBLE_DEVICES, an index into the trainer; the
    # runner expands $parent, the main run's MLflow run, off its manifest.
    assert (
        fold_1.startswith("CUDA_VISIBLE_DEVICES=MIG-x ")
        and "trainer.devices=[0]" in fold_1
    )
    for j, fold in ((1, fold_1), (2, fold_2)):
        layout = f"fold={j} data.n_folds=2 hydra.run.dir={base}/fold_{j}"
        assert fold.endswith(f"{layout} parent_run_id=$parent")
    assert not fold_2.startswith("CUDA_VISIBLE_DEVICES")


def test_the_submitters_read_the_top_tagging_catalogues() -> None:
    # The nine search catalogues sweep_status reports are hand-written, every regime of
    # the grid rows and the baseline alone of the others, and must keep to the replica's
    # budget; the train and eval ones are generated.
    searches = {
        path.name.removeprefix("run").removesuffix("_search.sh"): path
        for path in status.catalogues_of(ROOT, None, "top_tagging")
    }
    search = f"{TOP_TAGGING_ROOT}/pt_etarel_phirel/rundeepsets_search.sh"
    listed = _submit("submit_search.sh", "--list", search)
    folds = ("--folds", "2", "--gpus", "0,1")
    # Each dry run with the label and the count of the commands it prints: the train one
    # a main run and two folds.
    runs = [
        (_submit("submit_search.sh", "--only", "symm_lorentz", search), "[7/7]", 1),
        (
            _submit(
                "submit_train.sh", *folds, f"{TOP_TAGGING_ROOT}/runlorentznet_train.sh"
            ),
            "[1/1]",
            3,
        ),
        (
            _submit("submit_eval.sh", f"{TOP_TAGGING_ROOT}/runlorentznet_eval.sh"),
            "[1/1]",
            1,
        ),
    ]
    variants = [variant for variant, _, _ in generator.VARIANTS]

    assert set(searches) == set(TOP_TAGGING) - set(TOP_TAGGING_RECIPES)
    for row, path in searches.items():
        blocks = _blocks(path)
        assert [_variant(block) for block in blocks] == (
            variants if row in TOP_TAGGING_GRID else variants[:1]
        )
        for block in blocks:
            scl = "_scl" if block["data.method"] == "symm_loss" else ""
            assert block["experiment"] == f"top_tagging/{row}_100"
            assert block["hparams_search"] == f"top_tagging/{row}{scl}_optuna"
            assert block["hydra.sweeper.n_trials"] == "100"
            assert block["trainer.max_epochs"] == "50"
            assert "data.features" not in block
            assert "hydra.sweeper.storage" not in block
    assert listed.stdout.splitlines()[1].split() == [
        "1",
        "deepsets_nconst100_baseline",
        "top_tagging/deepsets_optuna",
        "100",
        "50",
    ]
    assert listed.stdout.splitlines()[7].split()[2] == "top_tagging/deepsets_scl_optuna"
    for found, label, count in runs:
        lines = [line for line in found.stdout.splitlines() if line.startswith("[")]
        assert found.returncode == 0, found.stderr
        assert len(lines) == count and all(line.startswith(label) for line in lines)
        assert not any("hls4ml" in line for line in lines)


@pytest.mark.parametrize("label", sorted(TOP_TAGGING_FEATURES))
def test_a_top_tagging_feature_set_adds_its_columns_and_its_database(
    label: str,
) -> None:
    # Block for block the default set's catalogue, with the two overrides that send the
    # trials to a database of the feature set's own.
    directory = ROOT / TOP_TAGGING_ROOT / label
    tasks = ("search", "train", "eval")

    assert {path.name for path in directory.iterdir()} == {
        f"run{row}_{task}.sh" for row in TOP_TAGGING_GRID for task in tasks
    }
    for row in TOP_TAGGING_GRID:
        storage = f"'sqlite:///logs/optuna/top_tagging/{label}/{row}.db?timeout=600'"
        added = {
            "data.features": TOP_TAGGING_FEATURES[label],
            "hydra.sweeper.storage": storage,
        }
        default = _blocks(directory.parent / "pt_etarel_phirel" / f"run{row}_search.sh")
        catalogue = directory / f"run{row}_search.sh"
        assert _blocks(catalogue) == [block | added for block in default]
        found = _submit("submit_search.sh", "--only", "symm_lorentz", str(catalogue))
        (line,) = (line for line in found.stdout.splitlines() if line.startswith("["))
        assert found.returncode == 0, found.stderr
        assert line.startswith("[7/7]") and f"/top_tagging/{label}/{row}.db" in line


@pytest.mark.parametrize("label", sorted(TOP_TAGGING_FEATURES))
def test_sweep_status_reports_a_top_tagging_feature_set(
    label: str, tmp_path: Path
) -> None:
    # The MLP's SO(3) SCL study holds 100 trials in the feature set's own database and
    # none in the default set's; the set's 35 studies are read from its own catalogues.
    study = "top_tagging_mlp_nconst100_symm_loss_so3"
    _study(tmp_path / "mlp.db", [0.5] * 100, study)
    rows = status.collect(ROOT, str(tmp_path), True, label=label, dataset="top_tagging")
    found = subprocess.run(
        [sys.executable, "scripts/experiments/sweep_status.py", "--commands"]
        + ["--dataset", "top_tagging", "--features", label.replace("_", ",")]
        + ["--db-root", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    commands = [line for line in found.stdout.splitlines() if line.startswith("bash")]

    assert len(rows) == len(TOP_TAGGING_GRID) * len(generator.VARIANTS)
    assert {row["script"].rsplit("/", 1)[0] for row in rows} == {
        f"{TOP_TAGGING_ROOT}/{label}"
    }
    assert {row["study"]: row["done"] for row in rows}[study] == 100
    assert found.returncode == 0, found.stderr
    assert commands and all(f"{TOP_TAGGING_ROOT}/{label}/" in c for c in commands)


def test_a_top_tagging_feature_set_logs_apart_from_hls4ml() -> None:
    # scripts/experiments/hls4ml/<label>/ and scripts/experiments/top_tagging/<label>/
    # hold catalogues of one name, whose drivers would otherwise share a log directory.
    # sweep_status.py looks for the logs where lib.sh names them.
    script = f'. "{LIB}"; for f in "$@"; do catalogue_stem "$f"; echo; done'
    paths = [
        f"scripts/experiments/{dataset}/{label}run{row}_search.sh"
        for dataset, label, row in [
            ("hls4ml", "", "vn"),
            ("hls4ml", "px_py_pz_e/", "deepsets"),
            ("hls4ml", "pt_etarel_phirel/", "deepsets"),
            ("top_tagging", "", "vn"),
            ("top_tagging", "pt_etarel_phirel/", "deepsets"),
            ("top_tagging", "pt_eta_phi/", "deepsets"),
        ]
    ]
    found = subprocess.run(
        ["bash", "-c", script, "_", *paths], capture_output=True, text=True, check=True
    )
    stems = [
        "hls4ml_runvn_search",
        "px_py_pz_e_rundeepsets_search",
        "pt_etarel_phirel_rundeepsets_search",
        "top_tagging_runvn_search",
        "top_tagging_pt_etarel_phirel_rundeepsets_search",
        "top_tagging_pt_eta_phi_rundeepsets_search",
    ]

    assert found.stdout.split() == stems
    assert [status.driver_log_dir(Path(path)) for path in paths] == [
        f"logs/searches/{stem}" for stem in stems
    ]


def _main(monkeypatch: pytest.MonkeyPatch, script: str, *args: object) -> None:
    module = load_script(f"scripts/analysis/{script}.py")
    monkeypatch.setattr(sys, "argv", [f"{script}.py", *map(str, args)])
    module.main()


def _top_tagging_outputs(path: Path, top: list[float], qcd: list[float]) -> None:
    # Five top jets, then five qcd jets, each scored by its logit of top over a zero
    # logit of qcd; the layout of the probe's .npz.
    logits = np.zeros((10, 2), dtype=np.float32)
    logits[:, 1] = top + qcd
    labels = np.array([1] * 5 + [0] * 5, dtype=np.int8)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, logits_clean=logits, labels=labels)


def test_the_top_tagging_summary_counts_as_the_probe_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    # Hand-counted on the main run: 4 top and 2 qcd jets on the right side of zero
    # (accuracy 0.6), 18 of the 25 top-qcd pairs in order (AUC 0.72). The 30 % threshold
    # is the top score 4, which no qcd jet passes, so the floor reads n_B = 5; the 50 %
    # one is 3, which the qcd jets at 3.5 and 3.2 pass (5 / 2). Fold 2 is perfect.
    run = tmp_path / "logs/eval/top_tagging/lorentznet/nconst100/baseline"
    scores = ([5.0, 4.0, 3.0, 2.0, -1.0], [3.5, 3.2, 0.5, -2.0, -3.0])
    for name in ("main", "fold_1"):
        _top_tagging_outputs(run / f"outputs/{name}.npz", *scores)
    _top_tagging_outputs(
        run / "outputs/fold_2.npz", [5, 4, 3, 2, 1], [-1, -2, -3, -4, -5]
    )
    summary = load_script("scripts/analysis/top_tagging_summary.py")
    main, folds = summary.run_figures(run)
    with np.load(run / "outputs/main.npz") as outputs:
        probe = clean_metrics(
            outputs["logits_clean"], outputs["labels"], ("qcd", "top")
        )
    _main(monkeypatch, "top_tagging_summary", run)
    printed = capsys.readouterr().out.splitlines()

    assert main == pytest.approx(
        {"acc": 0.6, "auc": 0.72, "rejection_es30": 5.0, "rejection_es50": 2.5}
    )
    perfect = {"acc": 1.0, "auc": 1.0, "rejection_es30": 5.0, "rejection_es50": 5.0}
    assert folds == [main, perfect]
    assert main["rejection_es30"] == probe[key(None, "rejection_es30", "top")]
    assert main["auc"] == pytest.approx(probe[key(None, "auc", "top")])
    assert printed[2].split()[:5] == ["lorentznet", "folds", "(2)", "0.8000", "±"]
    assert any("2201.08187" in line for line in printed)


def _saved_config(
    run: Path, method: str, scheme: str, features: str, subdir: str
) -> None:
    # What the summary reads of the configuration Hydra saves in a run directory.
    (run / ".hydra").mkdir(parents=True)
    (run / ".hydra/config.yaml").write_text(
        f"data:\n  method: {method}\n  augmentation_scheme: {scheme}\n"
        f"  features: {features}\nresults_table:\n  subdir: {subdir}\n"
    )


def test_the_top_tagging_summary_writes_one_csv_row_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An embedded row in the default layout and a grid row under its feature set, each
    # evaluated on a main run and one fold.
    evals = tmp_path / "logs/eval/top_tagging"
    runs = [
        evals / "lorentznet/nconst100/baseline",
        evals / "pt_eta_phi/mlp/nconst100/symm_so2",
    ]
    _saved_config(runs[0], "augmentation", "none", "[px, py, pz, e]", "embedded")
    _saved_config(runs[1], "symm_loss", "so2", "[pt, eta, phi]", "null")
    for run in runs:
        _top_tagging_outputs(
            run / "outputs/main.npz", [5, 4, 3, 2, -1], [3.5, 3.2, 0.5, -2, -3]
        )
        _top_tagging_outputs(
            run / "outputs/fold_1.npz", [5, 4, 3, 2, 1], [-1, -2, -3, -4, -5]
        )
    table = tmp_path / "literature_figures.csv"
    summary = load_script("scripts/analysis/top_tagging_summary.py")
    _main(monkeypatch, "top_tagging_summary", *runs, "--csv", table)
    lines = ["table,row,regime,run,acc,auc,rejection_es30,rejection_es50,eval_dir"]
    heads = ("embedded,lorentznet,baseline", "pt_eta_phi,mlp,symm_so2")
    for run, head in zip(runs, heads):
        main, (fold,) = summary.run_figures(run)
        for name, values in (("main", main), ("fold_1", fold)):
            lines.append(",".join((head, name, *map(str, values.values()), str(run))))

    assert table.read_bytes().decode() == "\r\n".join(lines) + "\r\n"


def _synthesis_builds() -> list:
    # Every synthesise_vn.py command of the synthesis catalogue that builds a project,
    # parsed by the script itself; neither Verilator nor Vivado is needed to parse one.
    synth = load_script("scripts/synthesis/synthesise_vn.py")
    text = (ROOT / "scripts/synthesis/runsynthesis.sh").read_text()
    prefix = "# python3 scripts/synthesis/synthesise_vn.py "
    commands = [
        shlex.split(line.removeprefix(prefix))
        for line in text.replace(" \\\n#     ", " ").splitlines()
        if line.startswith(prefix)
    ]
    parsed = [
        synth.parse_args([*argv, "--no-cosim", "--no-vivado"]) for argv in commands
    ]
    return [args for args in parsed if not args.report_only]


def test_every_synthesis_build_reads_one_evaluation_at_one_of_two_flows() -> None:
    builds = _synthesis_builds()
    flows = {
        (args.clock, args.latency_cutoff, args.clock_uncertainty) for args in builds
    }

    assert len(builds) == 25
    assert flows == {(5.0, 4.2, 0.02), (2.0, 2.7, 0.0)}
    assert all(args.ternary == "aware" for args in builds)
    assert all(
        args.outputs_npz == args.export_dir.parent / "main.npz" for args in builds
    )


def test_the_fpga_design_list_names_what_the_catalogue_synthesises() -> None:
    builds = {args.out: args.export_dir for args in _synthesis_builds()}
    with (ROOT / "scripts/analysis/fpga_designs.csv").open(newline="") as handle:
        ours = [row for row in csv.DictReader(handle) if not row["published"]]
    named = {
        Path(row["synthesis_dir"]): Path(row["eval_dir"]) / "outputs/main_hgq"
        for row in ours
    }

    assert len(named) == len(ours) == 23
    assert named.items() <= builds.items()


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _evaluation(outputs: Path, label: str, epoch: int, ebops: int, right: int) -> None:
    # Ten jets of class 0, of which the first `right` are tagged right, and the export
    # of a checkpoint of that epoch.
    logits = np.zeros((10, 5), dtype=np.float32)
    logits[right:, 1] = 1.0
    outputs.mkdir(parents=True, exist_ok=True)
    np.savez(outputs / f"{label}.npz", logits_clean=logits, labels=np.zeros(10))
    export = {"ebops": ebops, "nconstituents": 16}
    export["ckpt_path"] = f"/host/repo/logs/train/x/checkpoints/epoch_{epoch}.ckpt"
    (outputs / f"{label}_hgq").mkdir()
    (outputs / f"{label}_hgq/export.json").write_text(json.dumps(export))


def _fpga_inputs(tables, synthesis: dict[str, str]) -> None:
    # In the working directory: a published design beside one of ours, evaluated on its
    # main run and two folds, whose synthesis.csv ends with the row `synthesis`.
    runs = (("main", 7, 100, 9), ("fold_1", 3, 10, 6), ("fold_2", 4, 20, 8))
    for label, epoch, ebops, right in runs:
        _evaluation(Path("eval/outputs"), label, epoch, ebops, right)
    row = dict.fromkeys((*tables.FROM_SYNTHESIS, *tables.UNRELEASED), "1")
    row |= {"ebops": "100", "export_dir": "/host/repo/logs/eval/x/outputs/main_hgq"}
    _write_rows(Path("syn/synthesis.csv"), [row | synthesis])
    published = dict.fromkeys(tables.FROM_PUBLISHED, "2") | {"design": "theirs"}
    _write_rows(Path("published.csv"), [published | {"acc_frac": "0.7"}])
    design = dict.fromkeys(tables.LABELS, "x") | {"table_N": "16", "published": ""}
    design |= {"protocol": "best < 100 ns", "eval_dir": "eval", "synthesis_dir": "syn"}
    theirs = {"design_id": "theirs", "protocol": "published", "published": "theirs"}
    theirs |= {"eval_dir": "", "synthesis_dir": ""}
    _write_rows(Path("designs.csv"), [design | theirs, design])


def _fpga_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ("out", "--designs", "designs.csv", "--published", "published.csv")
    _main(monkeypatch, "fpga_tables", *argv)


def test_the_fpga_tables_copy_the_synthesis_and_summarise_the_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    tables = load_script("scripts/analysis/fpga_tables.py")
    # Over the budget in Vivado, so picked by estimate.
    done = {"acc_micro_alkaid": "0.9", "latency_ns": "120", "vivado_done": "True"}
    _fpga_inputs(tables, done)
    _fpga_tables(monkeypatch)
    rows = list(csv.DictReader(Path("out/comparison_n16.csv").open()))
    (vivado,) = csv.DictReader(Path("out/vivado_final.csv").open())
    folds = ("fold_epochs", "test_acc_folds_frac", "ebops_folds")

    assert sorted(path.name for path in Path("out").iterdir()) == [
        "comparison_n16.csv",
        "vivado_final.csv",
    ]
    assert [row["test_acc_main_frac"] for row in rows] == ["0.7", "0.9"]
    assert [row["protocol"] for row in rows] == [
        "published",
        "picked < 100 ns by estimate",
    ]
    assert [row["n_folds"] for row in rows] == ["0", "2"]
    assert float(rows[1]["test_acc_fold_mean_frac"]) == pytest.approx(0.7)
    assert float(rows[1]["test_acc_fold_std_frac"]) == pytest.approx(0.02**0.5)
    assert (rows[1]["epoch"], rows[1]["ebops_main"]) == ("7", "100")
    assert [rows[1][column] for column in folds] == ["3;4", "0.6;0.8", "10;20"]
    assert rows[1]["train_run_dir"] == "logs/train/x"
    assert vivado["export_dir"] == "logs/eval/x/outputs/main_hgq"
    assert not set(tables.UNRELEASED) & set(vivado)


def test_the_fpga_tables_refuse_a_synthesis_row_before_its_vivado_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    tables = load_script("scripts/analysis/fpga_tables.py")
    _fpga_inputs(tables, {"latency_ns": "nan", "vivado_done": "False"})

    with pytest.raises(SystemExit, match="Vivado"):
        _fpga_tables(monkeypatch)


def test_the_trigger_words_clamp_and_round_half_up_on_the_port_rows() -> None:
    words = load_script("scripts/analysis/input_words.py")
    pt = torch.tensor([0.124, 0.125, 5000.0])
    angles = torch.tensor([-3.0, 2.5, 2.0**-9, -(2.0**-9) - 1e-4])
    # The leader second and a padded row: sorted, measured from the leader, phi wrapped.
    jet = torch.tensor([[[10.0, 0.5, 3.0], [20.0, 0.1, -3.0], [0.0, 0.0, 0.0]]])
    rows = torch.tensor(
        [[[20.0, 0.0, 0.0], [10.0, 0.4, 6.0 - 2 * torch.pi], [0.0] * 3]]
    )

    # The expected values also pin the words of configs/algorithm/vn_hgq.yaml.
    assert words.word(pt, words.PT_KIF).tolist() == [0.0, 0.25, 4095.75]
    assert words.word(angles, words.ANGLE_KIF).tolist() == [
        -2.0,
        2.0 - 2.0**-8,
        2.0**-8,
        -(2.0**-8),
    ]
    torch.testing.assert_close(words.port_rows(jet), rows)
