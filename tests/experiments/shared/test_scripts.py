"""Tests that every experiment script starts without wandb and needs no wandb account."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

SCRIPTS = [
    "experiments.statistics",
    "experiments.warcraft.run",
    "experiments.warcraft.consistency",
    "experiments.warcraft.generalisation",
    "experiments.visudo.run",
    "experiments.visudo.consistency",
    "experiments.visudo.reproduce",
]

EVALUATION_SCRIPTS = [
    "experiments.warcraft.consistency",
    "experiments.warcraft.generalisation",
    "experiments.visudo.consistency",
    "experiments.visudo.reproduce",
]


def _python(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")])
    env.pop("WANDB_API_KEY", None)
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("module", SCRIPTS)
def test_script_help_runs(module):
    completed = _python("-m", module, "--help")

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("module", EVALUATION_SCRIPTS)
def test_evaluation_script_takes_a_checkpoint_and_a_config(module):
    completed = _python("-m", module, "--help")

    assert "--ckpt" in completed.stdout
    assert "--config" in completed.stdout


@pytest.mark.parametrize("module", EVALUATION_SCRIPTS)
def test_evaluation_script_requires_a_checkpoint(module):
    completed = _python("-m", module)

    assert completed.returncode == 2
    assert "--ckpt" in completed.stderr


def test_importing_the_scripts_does_not_import_wandb():
    imports = "; ".join(f"import {module}" for module in SCRIPTS)
    probe = f"import sys; {imports}; print('wandb' in sys.modules)"

    completed = _python("-c", probe)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == "False"
