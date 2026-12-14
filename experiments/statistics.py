"""Aggregate per-run metrics from a results file into mean, standard error and median statistics."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch


def parse_results(file_path: str | Path) -> dict[str, list[list[float]]]:
    """Map each metric name to one list of float components per unique run ID."""
    regex = re.compile(
        r"Run\s+(?P<run_id>\w+).*?:\s+(?P<metric_name>[\w_]+)\s+=\s+(?P<values_str>.*)"
    )

    runs: dict[str, dict[str, list[float]]] = {}

    with open(file_path, "r") as f:
        for line in f:
            match = regex.search(line)
            if not match:
                continue

            run_id = match.group("run_id")
            metric_name = match.group("metric_name")
            values_str = match.group("values_str")

            try:
                values = [float(v.strip()) for v in values_str.split(",") if v.strip()]
            except ValueError:
                continue

            if run_id not in runs:
                runs[run_id] = {}

            runs[run_id][metric_name] = values

    metrics_data: dict[str, list[list[float]]] = {}
    for run_data in runs.values():
        for metric_name, values in run_data.items():
            if metric_name not in metrics_data:
                metrics_data[metric_name] = []
            metrics_data[metric_name].append(values)

    return metrics_data


def compute_statistics(data: list[float]) -> dict[str, str]:
    """Return mean, standard error and median statistics of scalar samples as formatted strings."""
    t = torch.tensor(data, dtype=torch.float64)
    n = t.numel()

    m = torch.mean(t)
    s = torch.std(t)
    se = s / torch.sqrt(torch.tensor(n, dtype=torch.float64))

    med = torch.quantile(t, 0.5)
    p25 = torch.quantile(t, 0.25)
    p75 = torch.quantile(t, 0.75)

    d75 = p75 - med
    d25 = med - p25

    return {
        "mean_2std": f"{m.item():.4f} +- {2 * s.item():.4f}",
        "mean_sem": f"{m.item():.4f} +- {se.item():.4f}",
        "median_perc": f"{med.item():.4f} + {d75.item():.4f} - {d25.item():.4f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute aggregated statistics from results files using torch."
    )
    parser.add_argument("file_path", type=str, help="Path to the results .txt file.")
    args = parser.parse_args()

    file_path = Path(args.file_path)
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        return

    metrics_data = parse_results(file_path)

    if not metrics_data:
        print("No valid metrics found in the file.")
        return

    print(f"Results for: {file_path.name}")
    for metric_name, samples in metrics_data.items():
        if not samples:
            continue

        num_components = len(samples[0])
        print(f"\nMetric: {metric_name} ({len(samples)} unique runs)")

        for i in range(num_components):
            component_data = [s[i] for s in samples]
            stats = compute_statistics(component_data)

            header = f"  Component {i}:" if num_components > 1 else "  Summary:"
            print(header)
            print(f"    1. {stats['mean_2std']}")
            print(f"    2. {stats['mean_sem']}")
            print(f"    3. {stats['median_perc']}")


if __name__ == "__main__":
    main()
