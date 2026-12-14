"""Tests for the typed visual-Sudoku configuration."""

from __future__ import annotations

import pytest

from experiments.config import ConfigError
from experiments.visudo.config import GNNBackbone, GNNLayerType, parse_config


# ── Happy paths ───────────────────────────────────────────────────────


def test_default_samples():
    """The cells latent defaults to 100 Monte-Carlo samples."""
    assert parse_config({"latent": "cells"}).inference.num_samples == 100


def test_cells_default_backbone_is_gnn():
    """A bare cells latent defaults to a (SAGE) grid-GNN backbone."""
    cfg = parse_config({"latent": "cells"})
    assert isinstance(cfg.latent.backbone, GNNBackbone)
    assert cfg.latent.backbone.layer_type == GNNLayerType.SAGE


def test_backbone_gat_gnn_maps_to_gat_layers():
    """backbone='gat_gnn' selects a GNN backbone with GAT layers."""
    cfg = parse_config({"latent": "cells", "backbone": "gat_gnn"})
    assert isinstance(cfg.latent.backbone, GNNBackbone)
    assert cfg.latent.backbone.layer_type == GNNLayerType.GAT


def test_gnn_backbone_keeps_its_defaults():
    """A bare cells latent keeps the GNN defaults of 3 layers, 4 heads, no dropout."""
    cfg = parse_config({"latent": "cells"})
    assert cfg.latent.backbone.num_layers == 3
    assert cfg.latent.backbone.heads == 4
    assert cfg.latent.backbone.dropout_p == 0.0


# ── Error paths ───────────────────────────────────────────────────────


def test_unknown_key_rejected():
    """An unknown (typo'd) key is a hard error (extra='forbid')."""
    with pytest.raises(ConfigError):
        parse_config({"latent": "cells", "nonsense": 1})


@pytest.mark.parametrize("key,value", [("hidden_size", 64), ("d_model", 32)])
def test_unknown_keys_rejected(key, value):
    """Keys that are not part of the config schema are rejected."""
    with pytest.raises(ConfigError):
        parse_config({"latent": "cells", key: value})


# ── Paper settings ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "backbone,layer_type,num_layers",
    [("gnn", GNNLayerType.SAGE, 3), ("gat_gnn", GNNLayerType.GAT, 9)],
)
def test_paper_setting_parses_to_gnn_cells(backbone, layer_type, num_layers):
    raw = {"latent": "cells", "backbone": backbone, "num_layers": num_layers}
    cfg = parse_config(raw)
    assert isinstance(cfg.latent.backbone, GNNBackbone)
    assert cfg.latent.backbone.layer_type == layer_type
    assert cfg.latent.backbone.num_layers == num_layers


@pytest.mark.parametrize(
    "raw",
    [
        {"latent": "mixture"},
        {"latent": "recurrent"},
        {"latent": "ssm"},
        {"latent": "constraints"},
        {"latent": "cells", "backbone": "indep"},
        {"latent": "cells", "backbone": "mixture"},
        {"latent": "cells", "backbone": "transformer"},
    ],
)
def test_unknown_options_rejected(raw):
    with pytest.raises(ConfigError):
        parse_config(raw)


# ── Shipped run configs ───────────────────────────────────────────────

def _shipped(name):
    from pathlib import Path

    return Path(__file__).resolve().parents[3] / "experiments/visudo/configs" / name


@pytest.mark.parametrize("name", ["visudo-4.yaml", "visudo-9.yaml"])
def test_shipped_config_is_a_flat_run_config(name):
    from experiments.utils import load_yaml

    raw = load_yaml(str(_shipped(name)))

    assert raw["seed"] == 0
    assert not any(isinstance(value, dict) for value in raw.values())
    assert not {"debug", "model", "estimator"} & raw.keys()


@pytest.mark.parametrize(
    "name,grid_size,layer_type,num_layers,num_samples,max_epochs,kl_weight",
    [
        ("visudo-4.yaml", 4, GNNLayerType.SAGE, 3, 1000, 100, 1.0),
        ("visudo-9.yaml", 9, GNNLayerType.GAT, 9, 10000, 500, 1.0),
    ],
)
def test_shipped_config_parses_to_paper_setting(
    name, grid_size, layer_type, num_layers, num_samples, max_epochs, kl_weight
):
    from experiments.utils import load_yaml

    cfg = parse_config(load_yaml(str(_shipped(name))))

    assert cfg.grid_size == grid_size
    assert cfg.relaxation == pytest.approx(1e-12)
    assert isinstance(cfg.latent.backbone, GNNBackbone)
    assert cfg.latent.backbone.layer_type == layer_type
    assert cfg.latent.backbone.num_layers == num_layers
    assert cfg.inference.num_samples == num_samples
    assert cfg.inference.gradient_estimator == "rloo"
    assert cfg.inference.kl_weight == pytest.approx(kl_weight)
    assert cfg.training.lr == pytest.approx(1e-3)
    assert cfg.training.weight_decay == pytest.approx(1e-4)
    assert cfg.training.batch_size == 5
    assert cfg.training.max_epochs == max_epochs
    assert cfg.training.seed == 0


def test_seed_defaults_to_zero():
    assert parse_config({"latent": "cells"}).training.seed == 0


def test_runner_default_config_is_a_shipped_config():
    from experiments.visudo.run import runner

    assert runner.default_config == "experiments/visudo/configs/visudo-4.yaml"
    assert _shipped("visudo-4.yaml").is_file()
