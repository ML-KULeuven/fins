# Visual sudoku

Variational neurosymbolic inference for visual Sudoku: a perception model maps each
cell image to a digit distribution, a deterministic constraint layer scores
row/column/box/cell validity, and a soft-AND (`Conjunction`) turns those into a
puzzle-validity likelihood. The canonical metric is **`accuracy`** (logged as
`val/accuracy` / `test/accuracy`).

## Running

Run the entry point as a module from the repository root:

```bash
uv run python -m experiments.visudo.run --config experiments/visudo/configs/visudo-4.yaml
```

The ViSudo-PC puzzles download into `experiments/visudo/data/` on first run from https://linqs-data.soe.ucsc.edu/public/datasets/ViSudo-PC/v01/. If that host is unreachable, download the zip manually and save it as `experiments/visudo/data/ViSudo-PC_dimension::<N>_datasets::mnist_strategy::simple.zip`; the next run unpacks it.

Entry point: [run.py](run.py), an `ExperimentRunner` that monitors `val/accuracy` (mode `max`). Train/val/test plumbing is in `experiments/runner.py`.

**CLI flags** (beyond `--config`):

| Flag | Meaning |
|---|---|
| `--gpu <int>` | CUDA device index (default 0) |

Checkpoints are written under a subdir named `{latent}_gs{grid_size}_seed{seed}`.

## Config knobs (flat keys)

Parsed strictly: unknown keys are rejected.

- `latent`: `cells` (required)
- `backbone`: `gnn | gat_gnn` (`gat_gnn` forces GATv2 layers; `gnn` uses `layer_type`, default GraphSAGE)
- `num_layers`, `heads`, `dropout_p`, `layer_type`
- `grid_size`: `4` or `9`
- `gradient_estimator`: `rloo | indecater | …`; with `num_samples`, `kl_weight`, `kl_free_bits`

## Evaluation scripts

- [consistency.py](consistency.py) — SNIS effective-sample-size of the learned proposal (cells latent).
- [reproduce.py](reproduce.py) — reload a checkpoint and re-run test evaluation.

## Example configs

`configs/visudo-4.yaml` and `configs/visudo-9.yaml` are the paper settings.
