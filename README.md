# FiNS

FiNS is the code for "Approximate Bayesian inference with exchangeable distributions for neurosymbolic AI" ([paper](https://lennertdesmet.github.io/assets/papers/neurips2026.pdf)). It trains neural networks on neurosymbolic tasks by variational inference, using exchangeable distributions as the approximate posterior over the symbolic latent variables. It builds on [rebayes](https://github.com/LennertDeSmet/rebayes); `uv sync` installs its tag v0.2.5 as a dependency.

## Install

Python 3.12 or newer is required.

```bash
git clone https://github.com/ML-KULeuven/fins.git
cd fins
uv sync
```

`uv sync` installs the exact versions pinned in `uv.lock`.

## Data

The datasets download automatically on first run into the data folders next to the code: `experiments/warcraft/data/` and `experiments/visudo/data/`.

If the visudo download fails (for example because of certificate errors on the host), the error names the URL and the path of the zip file. Download the zip yourself and save it at that path; the next run unpacks it.

## Reproduce

Paper numbers are medians over 5 seeds (set `seed` in the config).

| Task | Metric | Paper | Command |
|---|---|---|---|
| Warcraft 12×12\* | same-cost accuracy | 99.7 | `uv run python -m experiments.warcraft.run --config experiments/warcraft/configs/warcraft-12.yaml` |
| Warcraft 30×30\* | same-cost accuracy | 98.6 | `uv run python -m experiments.warcraft.run --config experiments/warcraft/configs/warcraft-30.yaml` |
| Visual sudoku 4×4 | exact accuracy | 91.5 | `uv run python -m experiments.visudo.run --config experiments/visudo/configs/visudo-4.yaml` |
| Visual sudoku 9×9 | exact accuracy | 61.0 | `uv run python -m experiments.visudo.run --config experiments/visudo/configs/visudo-9.yaml` |

\* Both Warcraft configs use learning rate 5e-3 and weight decay 5e-2 instead of the paper's settings, which are unstable on the rewritten code.

Config keys are described in [experiments/warcraft/README.md](experiments/warcraft/README.md) and [experiments/visudo/README.md](experiments/visudo/README.md).

## Logging

Metrics are written as CSV under `runs/<experiment>/` by default (change it with `--csv-dir`). Pass `--wandb` to also log to Weights & Biases, with `--wandb-project` and `--wandb-entity` to choose the destination.

Evaluation scripts, each run as `uv run python -m <module> --help`:

- `experiments.warcraft.consistency`: effective sample size of the learned proposal on Warcraft.
- `experiments.warcraft.generalisation`: evaluate a checkpoint on a larger Warcraft grid.
- `experiments.visudo.consistency`: effective sample size of the learned proposal on visual sudoku.
- `experiments.visudo.reproduce`: reload a visual sudoku checkpoint and rerun the test evaluation.

## Hardware

The paper runs used a machine with two Nvidia L40S GPUs (48 GiB each). Reproducing all FiNS numbers takes about 25 GPU hours. Warcraft path solving runs Dijkstra on CPU workers through Ray, adapted from [torch-imle](https://github.com/uclnlp/torch-imle).

## Tests

```bash
uv run pytest
```

## Citation

```bibtex
@inproceedings{de2026approximate,
  title={Approximate Bayesian inference with exchangeable distributions for neurosymbolic AI},
  author={De Smet, Lennert},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## Licence

MIT, see [LICENSE](LICENSE).
