"""Tests for the typed Warcraft config parser (the validation boundary)."""

from __future__ import annotations

import pytest

from experiments.warcraft.config import ConfigError, parse_config

# ── Happy paths ──────────────────────────────────────────────────────────────


def test_num_samples_default():
    assert parse_config({"latent": "cells"}).inference.num_samples == 20


# ── Error paths ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw",
    [
        {"latent": "cells", "n_components": 0},
        {"latent": "cells", "num_workers": 0},
    ],
)
def test_invalid_values_rejected(raw):
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_unknown_key_rejected():
    with pytest.raises(ConfigError):
        parse_config({"latent": "cells", "estimator": "prior"})


def test_bad_enum_rejected():
    with pytest.raises(ConfigError):
        parse_config({"latent": "cells", "optimiser": "nonexistent"})


@pytest.mark.parametrize(
    "raw",
    [
        {"latent": "cells", "grid_size": 0},
        {"latent": "cells", "num_samples": -1},
        {"latent": "cells", "backbone": "mixture", "n_components": 0},
        {"latent": "cells", "relaxation": 0.0},
    ],
)
def test_out_of_range_rejected(raw):
    with pytest.raises(ConfigError):
        parse_config(raw)


# ── Paper settings ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("grid_size", [12, 30])
def test_paper_setting_parses_to_factorising_mixture_cells(grid_size):
    from experiments.warcraft.config import MixtureCellsBackbone

    raw = {
        "latent": "cells",
        "backbone": "mixture",
        "weights": "factorising",
        "component_model": "factorising",
        "grid_size": grid_size,
        "num_workers": 4,
    }
    cfg = parse_config(raw)
    backbone = cfg.latent.backbone
    assert isinstance(backbone, MixtureCellsBackbone)
    assert backbone.component_model == "factorising"
    assert backbone.weights == "factorising"
    assert cfg.latent.path.num_workers == 4


@pytest.mark.parametrize(
    "raw",
    [
        {"latent": "mixture"},
        {"latent": "path"},
        {"latent": "autoregressive"},
        {"latent": "cells", "backbone": "gnn"},
        {"latent": "cells", "backbone": "factorising"},
        {"latent": "cells", "backbone": "mixture", "component_model": "gat_gnn"},
        {"latent": "cells", "backbone": "mixture", "weights": "fixed"},
        {"latent": "cells", "path_cpf": "gnn"},
        {"latent": "cells", "path_cpf": "dijkstra"},
        {"latent": "cells", "dijkstra": "ray"},
        {"latent": "cells", "path_validity": "match"},
    ],
)
def test_unknown_options_rejected(raw):
    with pytest.raises(ConfigError):
        parse_config(raw)


# ── Shipped run configs ──────────────────────────────────────────────────────

def _shipped(name):
    from pathlib import Path

    return Path(__file__).resolve().parents[3] / "experiments/warcraft/configs" / name


@pytest.mark.parametrize("name", ["warcraft-12.yaml", "warcraft-30.yaml"])
def test_shipped_config_is_a_flat_run_config(name):
    from experiments.utils import load_yaml

    raw = load_yaml(str(_shipped(name)))

    assert raw["seed"] == 0
    assert not any(isinstance(value, dict) for value in raw.values())
    assert not {"debug", "eval_test_each_epoch", "dijkstra"} & raw.keys()


@pytest.mark.parametrize(
    "name,grid_size,relaxation,lr,weight_decay",
    [
        ("warcraft-12.yaml", 12, 1e-12, 5e-3, 5e-2),
        ("warcraft-30.yaml", 30, 1e-36, 5e-3, 5e-2),
    ],
)
def test_shipped_config_parses_to_release_setting(name, grid_size, relaxation, lr, weight_decay):
    from experiments.utils import load_yaml
    from experiments.warcraft.config import MixtureCellsBackbone

    cfg = parse_config(load_yaml(str(_shipped(name))))

    assert cfg.grid_size == grid_size
    assert cfg.relaxation == pytest.approx(relaxation)
    assert isinstance(cfg.latent.backbone, MixtureCellsBackbone)
    assert cfg.latent.backbone.n_components == 5
    assert cfg.latent.backbone.hidden_sizes == (32, 16)
    assert cfg.inference.num_samples == 20
    assert cfg.inference.gradient_estimator == "rloo"
    assert cfg.training.lr == pytest.approx(lr)
    assert cfg.training.weight_decay == pytest.approx(weight_decay)
    assert cfg.training.batch_size == 50
    assert cfg.training.max_epochs == 5
    assert cfg.training.seed == 0


def test_seed_defaults_to_zero():
    assert parse_config({"latent": "cells"}).training.seed == 0


def test_runner_default_config_is_a_shipped_config():
    from experiments.warcraft.run import runner

    assert runner.default_config == "experiments/warcraft/configs/warcraft-12.yaml"
    assert _shipped("warcraft-12.yaml").is_file()
