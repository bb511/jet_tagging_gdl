#!/usr/bin/env python3
"""Build the FPGA comparison tables from the evaluations and the synthesis outputs.

Each row of the design list, ``fpga_designs.csv`` beside this script, is one row of a
table. One of our designs names the evaluation that exported it, ``eval_dir``, and the
directory that its block of ``scripts/synthesis/runsynthesis.sh`` writes,
``synthesis_dir``, whose ``synthesis.csv`` must end with a row written after the Vivado
run; a published JEDI-linear design names its row of ``jedi_published.csv``. The test
accuracy and the hardware of one of our designs are those of its synthesis row, the
accuracy being alkaid's emulation of the main checkpoint on every test jet; each fold
contributes the micro accuracy of its ``.npz`` and the EBOPs of its export. A design
of the protocol ``best < 100 ns``, the most accurate that alkaid estimates under 100 ns,
gets the protocol ``picked < 100 ns by estimate`` where Vivado measures it over 100 ns.

Written to the output directory: ``comparison_n<N>.csv`` per hls4ml table,
``comparison_top_tagging_n100.csv`` with the AUC and the rejection of top against qcd,
and ``vivado_final.csv`` with the synthesis rows of the hls4ml designs. The list's paths
are read from the repository root::

    python3 scripts/analysis/fpga_tables.py notebooks/inputs/results/fpga
"""

import argparse
import csv
import json
from pathlib import Path

import common
import numpy as np
from top_tagging_summary import run_figures

DESIGNS = Path(__file__).with_name("fpga_designs.csv")
PUBLISHED = Path("notebooks/inputs/results/fpga/jedi_published.csv")
TOP_TAGGING_N = "100"
TOP_TAGGING_FIGURES = ("auc", "rejection_es30")
BUDGET_NS = 100.0
LABELS = ("table_N", "design_id", "architecture", "inputs", "eval_dir")
COLUMNS = [
    "table_N",
    "design_id",
    "source",
    "architecture",
    "inputs",
    "protocol",
    "nconstituents",
    "epoch",
    "train_run_dir",
    "eval_dir",
    "test_acc_main_frac",
    "test_acc_main_macro_frac",
    "n_test_jets",
    "n_folds",
    "test_acc_fold_mean_frac",
    "test_acc_fold_std_frac",
    "latency_ns",
    "latency_cycles",
    "clock_ns",
    "wns_ns",
    "fmax_mhz",
    "lut",
    "ff",
    "dsp",
    "alkaid_cost",
    "ebops_main",
    "ebops_fold_mean",
    "ebops_fold_std",
    "fold_epochs",
    "test_acc_folds_frac",
    "ebops_folds",
    "n_mismatch",
    "cosim_exact",
]
HARDWARE = (
    "latency_ns",
    "latency_cycles",
    "clock_ns",
    "wns_ns",
    "fmax_mhz",
    "lut",
    "ff",
    "dsp",
)
# Column of a synthesis row, synthesise_vn.py's CSV_FIELDS -> column of a table.
FROM_SYNTHESIS = {
    "acc_micro_alkaid": "test_acc_main_frac",
    "acc_macro_alkaid": "test_acc_main_macro_frac",
    "n_test": "n_test_jets",
    **{key: key for key in (*HARDWARE, "alkaid_cost", "n_mismatch", "cosim_exact")},
}
FROM_EXPORT = {"nconstituents": "nconstituents", "ebops": "ebops_main"}
# Column of jedi_published.csv -> column of a table.
FROM_PUBLISHED = {
    "nconstituents": "nconstituents",
    "epoch": "epoch",
    "acc_frac": "test_acc_main_frac",
    "ebops": "ebops_main",
    "da4ml_cost": "alkaid_cost",
    **{key: key for key in HARDWARE},
}
# Column of a table -> key of a fold pick, joined over the folds.
JOINED = {
    "fold_epochs": "epoch",
    "test_acc_folds_frac": "test_acc_frac",
    "ebops_folds": "ebops",
}
# Columns of a synthesis row that vivado_final.csv leaves out: beta, the configured
# constant rather than the scheduled beta of the picked epoch, and the host's project
# path and time of the run.
UNRELEASED = ("beta", "prj_dir", "timestamp")


def read_rows(path: Path) -> list[dict[str, str]]:
    """Every row of a CSV file, as text."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    """One JSON object."""
    return json.loads(path.read_text())


def from_root(path: str) -> Path:
    """An absolute path from its ``logs/`` on, relative to the repository root."""
    parts = Path(path).parts
    return Path(*parts[parts.index("logs") :])


def epoch(export: dict) -> int:
    """The epoch of the checkpoint ``.../epoch_<k>.ckpt`` the export was made from."""
    return int(Path(export["ckpt_path"]).stem.removeprefix("epoch_"))


def micro_accuracy(npz: Path) -> float:
    """The share of the jets of an outputs file whose largest logit is their class."""
    with np.load(npz) as outputs:
        right = outputs["logits_clean"].argmax(axis=1) == outputs["labels"]
    return float(right.mean())


def spread(values: list[float]) -> tuple[float, float]:
    """The mean and the sample standard deviation."""
    return float(np.mean(values)), float(np.std(values, ddof=1))


def fold_pick(outputs: Path, npz: Path) -> dict:
    """A fold's picked epoch, micro test accuracy and traced EBOPs."""
    export = read_json(outputs / f"{npz.stem}_hgq" / "export.json")
    return {
        "epoch": epoch(export),
        "test_acc_frac": micro_accuracy(npz),
        "ebops": export["ebops"],
    }


def fold_picks(outputs: Path) -> list[dict]:
    """The fold picks of an evaluation, in fold order."""
    npzs = outputs.glob("fold_*.npz")
    ordered = sorted(npzs, key=lambda npz: int(npz.stem.removeprefix("fold_")))
    return [fold_pick(outputs, npz) for npz in ordered]


def fold_cells(folds: list[dict]) -> dict:
    """The fold columns of a table row: their count alone without folds."""
    if not folds:
        return {"n_folds": 0}
    acc = [fold["test_acc_frac"] for fold in folds]
    ebops = [fold["ebops"] for fold in folds]
    cells = {"n_folds": len(folds)}
    cells["test_acc_fold_mean_frac"], cells["test_acc_fold_std_frac"] = spread(acc)
    cells["ebops_fold_mean"], cells["ebops_fold_std"] = spread(ebops)
    each = {col: [str(fold[key]) for fold in folds] for col, key in JOINED.items()}
    return cells | {col: ";".join(values) for col, values in each.items()}


def synthesis_row(design: dict[str, str], export: dict) -> dict[str, str]:
    """The last row synthesise_vn.py appended for the design, which must be of the
    evaluation's export and written after the Vivado run."""
    row = read_rows(Path(design["synthesis_dir"]) / "synthesis.csv")[-1]
    if float(row["ebops"]) != export["ebops"]:
        raise SystemExit(f"{design['synthesis_dir']} holds another export")
    if row["vivado_done"] != "True":
        raise SystemExit(f"{design['synthesis_dir']}: no row after a Vivado run")
    return row


def protocol(design: dict[str, str], synthesis: dict[str, str]) -> str:
    """The design's protocol, relabelled as picked by estimate where Vivado measures a
    best pick over the budget."""
    over = float(synthesis["latency_ns"]) > BUDGET_NS
    if design["protocol"] == "best < 100 ns" and over:
        return "picked < 100 ns by estimate"
    return design["protocol"]


def main_cells(export: dict, synthesis: dict[str, str]) -> dict:
    """The columns of the main checkpoint: its synthesis and its export."""
    cells = {column: synthesis[key] for key, column in FROM_SYNTHESIS.items()}
    cells |= {column: export[key] for key, column in FROM_EXPORT.items()}
    run_dir = from_root(export["ckpt_path"]).parents[1]
    return cells | {"epoch": epoch(export), "train_run_dir": str(run_dir)}


def top_tagging_cells(eval_dir: Path) -> dict:
    """The AUC and 1/eps_B at eps_S = 30 %, top against qcd: the main run's, and the
    folds' mean and sample standard deviation."""
    main, folds = run_figures(eval_dir)
    cells = {}
    for name in TOP_TAGGING_FIGURES:
        cells[f"{name}_main"] = main[name]
        mean_std = spread([fold[name] for fold in folds])
        cells[f"{name}_fold_mean"], cells[f"{name}_fold_std"] = mean_std
    return cells


def vivado_row(row: dict, synthesis: dict[str, str]) -> dict:
    """The row of vivado_final.csv: the design's ids, then its synthesis row."""
    ids = {key: row[key] for key in ("table_N", "design_id", "protocol")}
    kept = {key: value for key, value in synthesis.items() if key not in UNRELEASED}
    return ids | kept | {"export_dir": str(from_root(synthesis["export_dir"]))}


def our_design(design: dict[str, str]) -> tuple[dict, dict]:
    """The table row of one of our designs and its row of vivado_final.csv."""
    outputs = Path(design["eval_dir"]) / "outputs"
    export = read_json(outputs / "main_hgq" / "export.json")
    synthesis = synthesis_row(design, export)
    row = {key: design[key] for key in LABELS} | {"source": "ours"}
    row |= {"protocol": protocol(design, synthesis)} | main_cells(export, synthesis)
    row |= fold_cells(fold_picks(outputs))
    if design["table_N"] == TOP_TAGGING_N:
        row |= top_tagging_cells(Path(design["eval_dir"]))
    return row, vivado_row(row, synthesis)


def published_row(design: dict[str, str], record: dict[str, str]) -> dict:
    """The table row of a published design, its figures copied from its record."""
    row = {key: design[key] for key in (*LABELS, "protocol")} | {"n_folds": 0}
    row |= {column: record[key] for key, column in FROM_PUBLISHED.items()}
    return row | {"source": "published"}


def design_rows(design: dict[str, str], published: dict) -> tuple[dict, list[dict]]:
    """The table row of a design and its rows of vivado_final.csv, none or one."""
    if design["published"]:
        return published_row(design, published[design["published"]]), []
    row, vivado = our_design(design)
    return row, [] if design["table_N"] == TOP_TAGGING_N else [vivado]


def write_table(out: Path, n: str, rows: list[dict]) -> None:
    """Write the table of N, the top-tagging one with its two figures more."""
    if n != TOP_TAGGING_N:
        common.write_csv(out / f"comparison_n{n}.csv", rows, COLUMNS)
        return
    stats = ("main", "fold_mean", "fold_std")
    extra = [f"{name}_{stat}" for name in TOP_TAGGING_FIGURES for stat in stats]
    common.write_csv(out / "comparison_top_tagging_n100.csv", rows, COLUMNS + extra)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path, help="directory the tables are written to")
    parser.add_argument("--designs", type=Path, default=DESIGNS, help="design list")
    parser.add_argument(
        "--published",
        type=Path,
        default=PUBLISHED,
        help="published JEDI-linear designs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    published = {row["design"]: row for row in read_rows(args.published)}
    results = [design_rows(design, published) for design in read_rows(args.designs)]
    rows = [row for row, _ in results]
    for n in dict.fromkeys(row["table_N"] for row in rows):
        write_table(args.out, n, [row for row in rows if row["table_N"] == n])
    vivado = [row for _, design_vivado in results for row in design_vivado]
    common.write_csv(args.out / "vivado_final.csv", vivado, list(vivado[0]))


if __name__ == "__main__":
    main()
