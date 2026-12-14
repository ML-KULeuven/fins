"""Tests for the shared typed config primitives."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from torch.optim import SGD, AdamW

from experiments.config import (
    Inference,
    Optimiser,
    Training,
    optimizer_class,
)


def test_inference_defaults():
    inf = Inference(num_samples=20)
    assert inf.num_samples == 20
    assert inf.kl_weight == 1.0
    assert inf.kl_free_bits == 0.0
    assert inf.gradient_estimator is None


def test_training_defaults_and_optimiser_enum():
    tr = Training()
    assert tr.optimiser is Optimiser.ADAMW
    assert tr.batch_size > 0


def test_optimizer_class_maps_enum_to_torch():
    assert optimizer_class(Optimiser.ADAMW) is AdamW
    assert optimizer_class(Optimiser.SGD) is SGD


def test_frozen_and_extra_forbidden():
    # extra="forbid": an unknown key is a hard error (typo'd key).
    with pytest.raises(ValidationError):
        Inference(num_samples=10, typo=1)
    # frozen: mutation is rejected.
    inf = Inference(num_samples=10)
    with pytest.raises(ValidationError):
        inf.num_samples = 5


def test_positive_int_validation():
    with pytest.raises(ValidationError):
        Inference(num_samples=0)


def test_training_seed_defaults_to_zero():
    assert Training().seed == 0


def test_repo_ships_exactly_the_four_paper_configs():
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        pytest.skip("needs a git checkout to tell shipped files from ignored ones")

    # Tracked plus untracked-but-not-ignored: what a commit of the tree would ship.
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "experiments"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    configs = {
        path
        for path in listing.stdout.splitlines()
        if path.endswith((".yaml", ".yml")) and (root / path).is_file()
    }

    assert configs == {
        "experiments/warcraft/configs/warcraft-12.yaml",
        "experiments/warcraft/configs/warcraft-30.yaml",
        "experiments/visudo/configs/visudo-4.yaml",
        "experiments/visudo/configs/visudo-9.yaml",
    }
