#!/usr/bin/env python3
"""Enqueue the hls4ml optimum at N = 150 as the first trial of a top-tagging study.

It covers the 109 studies of the search catalogues of scripts/experiments/top_tagging/
outside quantised/: the five grid rows in every regime and feature set, and vn and the
three moment rows in the baseline. Each starts from the best of the first 200 completed
trials (``make_train_catalogues.best_trial``) of the hls4ml study of the same row,
regime and feature set at N = 150, its parameters given by name. The one-block searches
of quantised/runvn_cheap_search.sh start otherwise, as its header says. Run it once per
feature set, before any driver of that set's search catalogues starts::

    python3 scripts/experiments/enqueue_hls4ml_optima.py --dry-run
    python3 scripts/experiments/enqueue_hls4ml_optima.py [--features pt,eta,phi]

Without ``--features`` it covers the replica's default set, [pt, etarel, phirel], and
the rows that pin their own columns. Every hls4ml study is read before anything is
written, and a study that already holds a trial is left alone.
"""

import argparse
from collections.abc import Iterator
from pathlib import Path

import optuna
from make_train_catalogues import (
    DEFAULT_LABEL,
    EMBEDDED,
    TOP_TAGGING_NCONSTITUENTS,
    TRIAL_BUDGET,
    VARIANTS_OF,
    Layout,
    _best_within_budget,
    _complete_trials,
    _features,
    follows_recipe,
    models_of,
    study_name,
)
from optuna.trial import FrozenTrial

REPO = Path(__file__).resolve().parents[2]
HLS4ML_NCONST = 150

# (top-tagging database, study, hls4ml database, study)
Pair = tuple[Path, str, Path, str]


def source_layout(row: str, layout: Layout) -> Layout:
    """The hls4ml layout a top-tagging row starts from: the same feature set for a grid
    row, the row's own columns for one that pins them."""
    if row in EMBEDDED:
        return Layout()
    default = tuple(DEFAULT_LABEL["top_tagging"].split("_"))
    return Layout(features=layout.features or default)


def pairs(root: Path, layout: Layout) -> Iterator[Pair]:
    """Every searched top-tagging study of ``layout`` beside the hls4ml study it starts
    from, both databases under ``root``."""
    (nconst,) = TOP_TAGGING_NCONSTITUENTS
    for row in (r for r in models_of(layout) if not follows_recipe(r, layout)):
        target = Path(layout.under(str(root / "top_tagging"))) / f"{row}.db"
        hls4ml = source_layout(row, layout).under(str(root / "hls4ml"))
        for _, method, scheme in VARIANTS_OF[row]:
            study = study_name(row, nconst, method, scheme, "top_tagging")
            origin = study_name(row, HLS4ML_NCONST, method, scheme)
            yield target, study, Path(hls4ml) / f"{row}.db", origin


def optimum(db: Path, study: str) -> FrozenTrial | None:
    """The trial ``make_train_catalogues.best_trial`` picks, None when the study has no
    completed trial."""
    complete = _complete_trials(db, study)
    best = _best_within_budget(complete, TRIAL_BUDGET)
    if best is None:
        return None
    # The pick holds the parameters as the strings a catalogue prints, while Optuna
    # matches an enqueued categorical value against the choices as it is: 64, not '64'.
    return next(t for t in complete if t.number == best[0])


def plan(root: Path, layout: Layout) -> list[tuple[Path, str, FrozenTrial, str]]:
    """Each study with the hls4ml trial it starts from and that trial's study.

    :raises SystemExit: when an hls4ml study has no completed trial.
    """
    starts = []
    for target, study, source, origin in pairs(root, layout):
        trial = optimum(source, origin)
        if trial is None:
            raise SystemExit(f"{source}: no completed trial of {origin}")
        starts.append((target, study, trial, origin))
    return starts


def enqueue(db: Path, study: str, params: dict[str, object]) -> bool:
    """Enqueue ``params`` as the first trial of ``study``; False, enqueueing nothing,
    when the study already holds a trial."""
    db.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{db}"
    # The sweeper's direction (configs/hparams_search/optuna.yaml), which Optuna refuses
    # to change once the study exists.
    loaded = optuna.create_study(
        study_name=study, storage=storage, direction="maximize", load_if_exists=True
    )
    if loaded.trials:
        return False
    loaded.enqueue_trial(params)
    return True


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the feature set, the databases' root and the dry run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--features",
        help="Comma-separated feature set of the grid rows, e.g. 'pt,eta,phi'; "
        "without it, pt,etarel,phirel and the rows that pin their columns.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO / "logs" / "optuna",
        help="The directory of the hls4ml/ and top_tagging/ study databases (default "
        "<repo>/logs/optuna).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the first trial of every study, those a real run leaves alone "
        "because they already hold trials included; write nothing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Enqueue every study's first trial, or print it under --dry-run."""
    args = _parse_args(argv)
    layout = Layout(features=_features(args.features), dataset="top_tagging")
    for target, study, trial, origin in plan(args.root, layout):
        line = f"{target} {study} <- trial {trial.number} of {origin}: {trial.params}"
        if not (args.dry_run or enqueue(target, study, trial.params)):
            line = f"{target} {study}: holds trials already, left alone"
        print(line)


if __name__ == "__main__":
    main()
