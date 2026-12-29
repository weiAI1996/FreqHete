"""Shared evaluation loop for training and offline reproduction."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .metrics import confusion_batch, scores


@torch.no_grad()
def evaluate(model, loader, device, *, mask_dir=None, expected_size=None):
    model.eval()
    rows = {}
    if mask_dir is not None:
        mask_dir = Path(mask_dir)
        mask_dir.mkdir(parents=True, exist_ok=True)
    for a, b, labels, names in loader:
        if expected_size and labels.shape[-2:] != (expected_size, expected_size):
            raise ValueError(f"Expected {expected_size} x {expected_size} inputs at {names[0]}")
        logits = model(a.to(device), b.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Non-finite logits in the batch containing {names[0]}")
        predictions = logits.argmax(1).byte().cpu().numpy()
        counts = confusion_batch(labels.numpy(), predictions)
        for name, prediction, row in zip(names, predictions, counts):
            if name in rows:
                raise ValueError(f"Duplicate input {name}")
            rows[name] = row.tolist()
            if mask_dir is not None:
                with (mask_dir / name).open("xb") as f:
                    Image.fromarray(prediction * 255).save(f, format="PNG")
    if not rows or len(rows) != len(loader.dataset):
        raise ValueError(f"Evaluated {len(rows)} of {len(loader.dataset)} samples")
    total = np.sum(list(rows.values()), axis=0, dtype=np.int64)
    report = {
        "pairs": len(rows),
        "counts": dict(zip(("tn", "fp", "fn", "tp"), total.tolist())),
        "metrics": scores(total),
    }
    return report, rows


def write_counts(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("name", "tn", "fp", "fn", "tp"))
        for name, counts in rows.items():
            writer.writerow((name, *counts))
