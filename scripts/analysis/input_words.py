#!/usr/bin/env python3
"""The macro test accuracy of float networks on their inputs and on the trigger's words.

The quantised designs read p_T in GeV and each angle in rad as the trigger's fixed-point
words, ``quantisation.pt_kif`` and ``angle_kif`` of ``configs/algorithm/vn_hgq.yaml``,
clamped to the word's range and rounded to its nearest step. A float network is
evaluated on the test split twice: on its stored inputs, and on the rows its quantised
port reads, rounded to those words. The rows of the vector neurons are sorted by p_T,
their angles measured from the leading constituent and, under ``axis_offset``, followed
by etarel and phirel; those of JEDI-linear are [p_T, etarel, phirel].

Each run directory is a training run, main or fold, with its ``.hydra/config.yaml``
and ``checkpoint_manifest.json``. Run from the repository root::

    python3 scripts/analysis/input_words.py <run dir> [<run dir> ...] --out words.csv
"""

import argparse
import inspect
import json
from pathlib import Path

import common
import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torchmetrics.classification import MulticlassAccuracy

from src.algorithms import JetTaggingModule, denorm_factors
from src.algorithms.components.geometry import _relative_angles, _sort_by_pt
from src.algorithms.vector_neurons import VectorNeurons
from src.data.components.augmentation import resolve_feature_indices
from src.data.hls4ml_datamodule import HLS4MLDataModule

VN_HGQ = OmegaConf.load(common.REPO_ROOT / "configs/algorithm/vn_hgq.yaml")
PT_KIF = tuple(VN_HGQ.quantisation.pt_kif)
ANGLE_KIF = tuple(VN_HGQ.quantisation.angle_kif)
CHUNK = 16384


def word(x: torch.Tensor, kif: tuple[int, int, int]) -> torch.Tensor:
    """Clamp to the word's range and round half up to its step, HGQ2's RND."""
    k, i, f = kif
    x = x.clamp(-k * 2.0**i, 2.0**i - 2.0**-f)
    return torch.floor(x * 2.0**f + 0.5) / 2.0**f


def words(rows: torch.Tensor) -> torch.Tensor:
    """Round (jets, N, F) rows [p_T, angle, ...] to the trigger's words."""
    angles = word(rows[..., 1:], ANGLE_KIF)
    return torch.cat([word(rows[..., :1], PT_KIF), angles], dim=-1)


def port_rows(x: torch.Tensor) -> torch.Tensor:
    """The rows of ``VectorNeuronsHGQ._prepare_inputs`` before its clamp: sorted by p_T,
    the angles measured from the leading constituent and zero on a padded row."""
    x = _sort_by_pt(x)
    pt = x[..., :1]
    relative = torch.stack(_relative_angles(x), dim=-1) * (pt > 0)
    return torch.cat([pt, relative, x[..., 3:]], dim=-1)


def net_inputs(
    module: JetTaggingModule, x: torch.Tensor, scales: torch.Tensor, on_words: bool
) -> torch.Tensor:
    """What the network reads of the stored rows *x*: the vector neurons read physical
    units, JEDI-linear the stored normalisation."""
    if isinstance(module, VectorNeurons):
        return words(port_rows(x * scales)) if on_words else x * scales
    return words(x * scales) / scales if on_words else x


@torch.no_grad()
def predict(net: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    return torch.cat([net(chunk) for chunk in inputs.split(CHUNK)])


def taken(cls: type[JetTaggingModule], hparams: dict) -> dict:
    """The hyperparameters that the class and its network still take.

    An older checkpoint holds keys since removed; the strict load of the weights checks
    that the network built is the one trained.
    """
    names = inspect.signature(cls.__init__).parameters.keys()
    names |= inspect.signature(cls.build_net).parameters.keys()
    return {key: value for key, value in hparams.items() if key in names}


def load_module(run_dir: Path, cfg: DictConfig) -> JetTaggingModule:
    """The run's network in the class that configs/algorithm/ now names for its row,
    since the run's own config can name a module that has moved.

    The checkpoint is looked up in the run's checkpoints/: the manifest's absolute path
    breaks when the run is moved.
    """
    (run,) = json.loads((run_dir / "checkpoint_manifest.json").read_text())["runs"]
    path = run_dir / "checkpoints" / Path(run["checkpoint_path"]).name
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    target = OmegaConf.load(f"configs/algorithm/{cfg.algorithm.name}.yaml")._target_
    cls = hydra.utils.get_class(target)
    module = cls(**taken(cls, checkpoint["hyper_parameters"]))
    module.load_state_dict(checkpoint["state_dict"])
    return module


def test_split(cfg: DictConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The run's columns of the test jets as stored, (jets, N, F), the factors that
    return them to physical units, (F,), and the labels, (jets,).

    Only the keys that fix the test jets are read: an older run's data config holds
    keys that the datamodule no longer takes.
    """
    data = cfg.data
    datamodule = HLS4MLDataModule(
        data.revision,
        data.cache_dir,
        nconstituents=data.nconstituents,
        full_axis=data.get("full_axis", False),
    )
    x, y = datamodule.load_split("test")
    features = list(data.features)
    x = x[..., resolve_feature_indices(features, datamodule.feature_names)].float()
    return x, denorm_factors(datamodule.norm_scales, features), y.argmax(dim=-1)


def accuracies(run_dir: Path) -> dict[str, object]:
    """The macro test accuracy of the run's network on its inputs and on the words."""
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    x, scales, labels = test_split(cfg)
    module = load_module(run_dir, cfg).eval()
    row = {"run_dir": str(run_dir)}
    for name, on_words in (("float", False), ("words", True)):
        logits = predict(module.net, net_inputs(module, x, scales, on_words))
        accuracy = MulticlassAccuracy(num_classes=logits.shape[1])(logits, labels)
        row[f"test_acc_macro_{name}_frac"] = float(accuracy)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dirs", nargs="+", type=Path, help="training run dirs")
    parser.add_argument("--out", type=Path, required=True, help="CSV written")
    args = parser.parse_args()
    rows = [accuracies(run_dir) for run_dir in args.run_dirs]
    common.write_csv(args.out, rows, list(rows[0]))


if __name__ == "__main__":
    main()
