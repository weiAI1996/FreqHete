"""Recompute the frequency ablation intervals and fixed-model fold statistics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from freqhete.data import manifest
from freqhete.profiles import ROOT

# Each entry consumes draws from the same random stream. Keep the original order.
ORDER = (
    "freq-full",
    "freq-circle",
    "freq-gaussian",
    "freq-low",
    "freq-mid",
    "freq-r040",
    "freq-r010",
    "freq-high",
)


def read_counts(path, names, size=512):
    rows = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["name"]
            counts = [int(row[key]) for key in ("tn", "fp", "fn", "tp")]
            if name in rows or min(counts) < 0 or sum(counts) != size * size:
                raise ValueError(f"Duplicate image or invalid counts for {name} in {path}")
            rows[name] = counts
    if set(rows) != set(names):
        raise ValueError(f"Different image list in {path}")
    return np.array([rows[name] for name in names], dtype=np.int64)


def pooled(counts):
    """Return foreground IoU and F1 for each collection of sampled images."""
    totals = counts.sum(axis=-2)
    fp, fn, tp = (totals[..., i] for i in (1, 2, 3))
    return tp / np.maximum(tp + fp + fn, 1), 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def bootstrap(tables):
    rng = np.random.default_rng(0)
    base = tables["freq-low"]
    n = len(base)
    stats = {}
    for name in ORDER:
        counts = tables[name]
        if not np.array_equal(counts[:, 2:].sum(1), base[:, 2:].sum(1)):
            raise ValueError(f"Ground-truth counts differ for {name}")
        draws = rng.integers(0, n, size=(2000, n))
        scores = pooled(counts[draws])[0]
        iou = pooled(counts)[0]
        record = {
            "iou": round(float(iou), 4),
            "ci": np.percentile(scores, (2.5, 97.5)).round(4).tolist(),
        }
        if name != "freq-low":
            # The two checkpoints must see exactly the same sampled tiles in each draw.
            draws = rng.integers(0, n, size=(2000, n))
            delta = pooled(counts[draws])[0] - pooled(base[draws])[0]
            low, high = np.percentile(delta, (2.5, 97.5))
            record.update(
                delta=round(float(iou - pooled(base)[0]), 4),
                delta_ci=[round(float(low), 4), round(float(high), 4)],
                sig=bool(low > 0 or high < 0),
            )
        stats[name] = record
    return stats


def fold_statistics(counts):
    """Split the evaluation set, keeping the same trained model in all folds."""
    runs = []
    for seed in range(200):
        indices = np.random.default_rng(seed).permutation(len(counts))
        runs.append([pooled(counts[group]) for group in np.array_split(indices, 5)])
    runs = np.array(runs)
    mean = runs.mean(axis=1)
    std = runs.std(axis=1, ddof=1)
    result = {}
    for i, key in enumerate(("iou", "f1")):
        result[key] = {
            "seed0": runs[0, :, i].round(4).tolist(),
            "seed0_mean": round(float(mean[0, i]), 4),
            "seed0_std": round(float(std[0, i]), 4),
            "mean_over_partitions": round(float(mean[:, i].mean()), 4),
            "mean_std_over_partitions": round(float(std[:, i].mean()), 4),
            "cv_percent": round(float(100 * std[:, i].mean() / mean[:, i].mean()), 2),
        }
    return result


def analyze(root):
    names = manifest("xiongan", "test")
    tables = {name: read_counts(root / name / "per_tile.csv", names) for name in ORDER}
    return {
        "bootstrap": bootstrap(tables),
        "five_fold_evaluation": fold_statistics(tables["freq-low"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory with <profile>/per_tile.csv for the eight frequency settings",
    )
    args = parser.parse_args()
    print(json.dumps(analyze(args.input_dir), indent=2))


if __name__ == "__main__":
    main()
