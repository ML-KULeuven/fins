# Warcraft shortest path

Shortest-path prediction on Warcraft terrain maps: an image of a `grid_size × grid_size`
map is encoded into per-cell costs, and a path is inferred from top-left to bottom-right.
Training is variational: the model optimises an ELBO with a Monte-Carlo gradient
estimator. The metric is the exact `same_cost` (the predicted path has the same cost as
the supervised optimum).

## Running

```bash
uv run python -m experiments.warcraft.run --config experiments/warcraft/configs/warcraft-12.yaml
```

Run it as a module (`-m experiments.warcraft.run`), not a bare script path, which would
shadow the `experiments` package.

The maps download into `experiments/warcraft/data/` on first run from
https://edmond.mpdl.mpg.de/api/access/datafile/102059.

## How a config is read

The YAML is a flat dict, one key per line. [config.py](config.py) validates it
(`RawConfig`, with `extra="forbid"`, so a typo is an error) and maps it to a nested,
immutable `ExperimentConfig`.

- Unknown keys are rejected.
- Omitted keys take the defaults documented below.

## The model

`latent: cells` is the only latent: `q(cells|image) · q(path|cells)`. The cell encoder is a
per-cell mixture (`MixtureCells`) of `K` factorising components with factorising mixing
weights, and the path is the Ray Dijkstra shortest path of the sampled cells.

| Key | Values / type | Default | Notes |
|---|---|---|---|
| `latent` | `cells` | required | |
| `backbone` | `mixture` | `mixture` | Per-cell mixture encoder. |
| `component_model` | `factorising` | `factorising` | Per-component network. |
| `weights` | `factorising` | `factorising` | Per-cell mixing weights. |
| `n_components` | int > 0 | `5` | Components mixed **within each cell**. |
| `hidden_sizes` | tuple[int] | `(32, 16)` | MLP widths of the factorising networks. |
| `num_workers` | int > 0 | `16` | Ray `num_cpus` for the Dijkstra solver. |
| `relaxation` | float in (0, 1) | `1e-12` | Truth degree of a violated constraint. |

## Common keys (all latents)

Inference (`Inference`):

| Key | Type | Default | Notes |
|---|---|---|---|
| `grid_size` | int > 0 | `12` | Map side length (e.g. 12, 18, 30). |
| `num_samples` | int > 0 | `20` | Monte-Carlo samples for the ELBO. |
| `gradient_estimator` | str \| null | `null` (rebayes default) | e.g. `rloo`. |
| `kl_weight` | float ≥ 0 | `1.0` | β-VAE multiplier on the KL term. |
| `kl_free_bits` | float ≥ 0 | `0.0` | Free-bits floor per latent dim; `0` disables. |

Training (`Training`):

| Key | Type | Default |
|---|---|---|
| `lr` | float > 0 | `1e-3` |
| `batch_size` | int > 0 | `1000` |
| `test_batch_size` | int > 0 \| null | `null` (reuse `batch_size`) |
| `weight_decay` | float ≥ 0 | `1e-3` |
| `optimiser` | `adamw` \| `adam` \| `adamax` \| `sgd` \| `rms` | `adamw` |
| `seed` | int | `0` |
| `max_epochs` | int > 0 | `200` |
| `gradient_clip_val` | float ≥ 0 | `0.3` |
| `gradient_clip_algorithm` | `norm` \| `value` | `norm` |
| `early_stopping_patience_epochs` | int > 0 \| null | `null` |
| `eval_test_each_epoch` | bool | `false` |
| `debug` | bool | `false` |

`eval_test_each_epoch: true` (or `--eval_test_each_epoch`) additionally evaluates the
**test** loader at every validation epoch and logs it as `test_epoch/same_cost`, next to
`val/same_cost`. It is for reporting only: the checkpoint and early-stopping monitor stay on
`val/same_cost`. `same_cost` is a Monte-Carlo estimate, so per-epoch values carry sampling
noise.

## wandb key naming

Logged keys are namespaced by split, so wandb groups them into panels:

| Namespace | Keys | Meaning |
|---|---|---|
| `train/` | `loss`, `same_cost`, `epoch_time`, `time_to_best`, `time_total` | Training progress. |
| `val/` | `loss`, `same_cost` | Validation evaluation; `val/same_cost` selects the checkpoint. |
| `test_epoch/` | `loss`, `same_cost` | Per-epoch test evaluation, when `eval_test_each_epoch` is on. |
| `test/` | `loss`, `same_cost` | The final test pass only, run once after training on the best checkpoint. |
| `best/` | `epoch`, `val_same_cost`, `test_same_cost`, `test_loss` | Summary scalars for the best checkpoint (flat names — one point per run, not curves). |

The final test pass runs on the **best** checkpoint and writes into `test/*`,
separate from the `test_epoch/*` curve. It is logged at `epoch = max_epochs`, one
past the last training epoch: index the curve by `epoch` (`0 … max_epochs - 1`)
and read the headline number from `best/test_same_cost`.

Logging is CSV only unless `--wandb` (or `wandb: true` in the YAML) is given; the wandb
project and entity come from `--wandb-project` / `--wandb-entity` or `WANDB_*`.

## Example configs

| File | What it is |
|---|---|
| [configs/warcraft-12.yaml](configs/warcraft-12.yaml) | 12×12 setting. |
| [configs/warcraft-30.yaml](configs/warcraft-30.yaml) | 30×30 setting. |
