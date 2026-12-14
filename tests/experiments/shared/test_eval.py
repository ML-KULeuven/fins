"""Tests for the checkpoint-evaluation helpers: run-config loading and weight loading."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

REPO = Path(__file__).resolve().parents[3]


class _Net(nn.Module):
    """Encoder whose shape is fixed, plus a prior whose shape follows the grid."""

    def __init__(self, cells: int, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = nn.Linear(3, 2)
        self.prior = nn.Parameter(torch.randn(cells, 5))
        self.register_buffer("scale", torch.rand(2))


def _save(module: nn.Module, path: Path, state: dict | None = None) -> Path:
    state = module.state_dict() if state is None else state
    torch.save({"state_dict": state}, path)
    return path


def _reference_load(module: nn.Module, ckpt_path: Path) -> None:
    """Load weights by dropping every tensor whose shape differs from the module's."""
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = state_dict["state_dict"]
    module_state = module.state_dict()

    kept = {}
    for key, value in state_dict.items():
        if key in module_state and module_state[key].shape != value.shape:
            continue
        kept[key] = value

    module.load_state_dict(kept, strict=False)


def _assert_same_state(left: nn.Module, right: nn.Module) -> None:
    left_state = left.state_dict()
    right_state = right.state_dict()

    assert left_state.keys() == right_state.keys()
    for key in left_state:
        assert torch.equal(left_state[key], right_state[key]), key


def test_load_weights_loads_every_tensor_at_the_trained_size(tmp_path):
    from experiments.eval import load_weights

    trained = _Net(cells=4, seed=0)
    fresh = _Net(cells=4, seed=1)
    ckpt = _save(trained, tmp_path / "best.ckpt")

    load_weights(fresh, ckpt)

    _assert_same_state(fresh, trained)


@pytest.mark.parametrize("change", ["missing", "unexpected"])
def test_load_weights_refuses_a_key_mismatch_at_the_trained_size(tmp_path, change):
    """Only a shape mismatch may leave a tensor out; a name mismatch is an error."""
    from experiments.eval import load_weights

    trained = _Net(cells=4, seed=0)
    state = trained.state_dict()
    if change == "missing":
        del state["scale"]
    else:
        state["extra"] = torch.zeros(1)
    ckpt = _save(trained, tmp_path / "best.ckpt", state)

    with pytest.raises((RuntimeError, KeyError, ValueError)):
        load_weights(_Net(cells=4, seed=1), ckpt)


def test_load_weights_at_a_new_size_matches_the_reference_loading(
    tmp_path, capsys
):
    from experiments.eval import load_weights

    trained = _Net(cells=4, seed=0)
    larger = _Net(cells=9, seed=1)
    expected = copy.deepcopy(larger)
    initial_prior = larger.prior.detach().clone()
    ckpt = _save(trained, tmp_path / "best.ckpt")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_weights(larger, ckpt)
    _reference_load(expected, ckpt)

    _assert_same_state(larger, expected)
    assert torch.equal(larger.prior, initial_prior)
    assert torch.equal(larger.encoder.weight, trained.encoder.weight)

    output = capsys.readouterr()
    reported = output.out + output.err + " ".join(str(w.message) for w in caught)
    assert "prior" in reported


def test_load_weights_moves_a_warcraft_12_checkpoint_onto_a_30_grid(tmp_path):
    """Only the grid-sized prior is left at its fresh value; the rest comes from 12x12."""
    from rebayes.core import Conduit

    from experiments.eval import load_weights
    from experiments.warcraft.assembly import build_model
    from experiments.warcraft.config import parse_config

    def conduit_at(grid_size: int, seed: int) -> Conduit:
        torch.manual_seed(seed)
        config = REPO / "experiments/warcraft/configs/warcraft-12.yaml"
        raw = yaml.safe_load(config.read_text())
        raw = {**raw, "grid_size": grid_size, "device": "cpu", "num_workers": 1}
        model = build_model(parse_config(raw))
        return Conduit(model.nelbo, lr=1e-3, metric=model.metrics)

    trained = conduit_at(12, seed=0)
    larger = conduit_at(30, seed=1)
    expected = conduit_at(30, seed=1)
    _assert_same_state(larger, expected)
    ckpt = _save(trained, tmp_path / "best.ckpt")

    load_weights(larger, ckpt)
    _reference_load(expected, ckpt)

    _assert_same_state(larger, expected)
    trained_state = trained.state_dict()
    unloaded = [
        key
        for key, value in larger.state_dict().items()
        if value.shape != trained_state[key].shape
        or not torch.equal(value, trained_state[key])
    ]
    assert unloaded == ["loss.left.distribution2.pf"]


def test_load_run_config_drops_run_bookkeeping_keys(tmp_path):
    from experiments.eval import load_run_config

    path = tmp_path / "hparams.yaml"
    path.write_text(
        yaml.safe_dump(
            {"seed": 3, "grid_size": 12, "checkpoint_dir": "checkpoints/x", "wandb": True}
        )
    )

    assert load_run_config(path) == {"seed": 3, "grid_size": 12}


@pytest.mark.parametrize(
    "experiment,config",
    [("warcraft", "warcraft-12.yaml"), ("visudo", "visudo-4.yaml")],
)
def test_load_run_config_reads_a_paper_config_the_parser_accepts(experiment, config):
    import importlib

    from experiments.eval import load_run_config

    parse_config = importlib.import_module(f"experiments.{experiment}.config").parse_config
    path = REPO / "experiments" / experiment / "configs" / config

    raw = load_run_config(path)

    assert raw == yaml.safe_load(path.read_text())
    parse_config(raw)
