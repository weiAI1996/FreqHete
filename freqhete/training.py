"""Optimization settings and the two documented training objectives."""

import inspect
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .profiles import PROFILES
from .weights import sha256

# The original deep-stem ResNet checkpoint includes classifier and extra BN buffers.
BACKBONE_SHA256 = "3c787a3a9d963f418e3ad7975a9040f5d3acfe8c38dd8da278b54ea56fb9d1b0"


def defaults(profile):
    cfg = PROFILES[profile]
    htcd = cfg.dataset == "htcd"
    return {
        "epochs": 150 if cfg.controlled else (600 if htcd else 400),
        "lr": 1e-4 if htcd else 5e-4,
        "paste_prob": 0.5 if htcd else 0.0,
        "pretrained": cfg.enhanced,
    }


def load_backbone(model, path):
    """Initialize both stems and all eight residual stages, leaving style gates untouched."""
    path = Path(path)
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    else:
        if sha256(path) != BACKBONE_SHA256:
            raise ValueError(
                "Unrecognized backbone file. See docs/training.md for the expected SHA-256."
            )
        options = (
            {"weights_only": True}
            if "weights_only" in inspect.signature(torch.load).parameters
            else {}
        )
        state = torch.load(path, map_location="cpu", **options)
    for encoder in (model.encoder_a, model.encoder_b):
        current = encoder.state_dict()
        for key, expected in current.items():
            if key.startswith("embedding."):
                continue
            if key not in state or state[key].shape != expected.shape:
                raise ValueError(f"Missing or incompatible backbone tensor {key}")
            current[key] = state[key]
        encoder.load_state_dict(current, strict=True)


def objective(logits, target, mode="archive"):
    """Compute the archived loss or the explicit changed-class formula in the paper."""
    weights = logits.new_tensor([0.2, 0.8])
    probs = logits.permute(0, 2, 3, 1).contiguous().view(logits.shape[0], -1, 2)
    pixels = target.reshape(-1)
    if mode == "archive":
        ce = F.cross_entropy(probs.view(-1, 2), pixels, weight=weights)
        # The original code sliced the two-class target to [..., :-1].
        # Its single background channel broadcasts over both predictions.
        truth = F.one_hot(target, num_classes=2).view(logits.shape[0], -1, 2)[..., :1]
        predictions = probs.softmax(-1)
        tp = (truth * predictions).sum((0, 1))
        fp = predictions.sum((0, 1)) - tp
        fn = truth.sum((0, 1)) - tp
        dice = 1 - ((2 * tp + 1e-5) / (2 * tp + fn + fp + 1e-5)).mean()
    elif mode == "paper":
        ce = F.cross_entropy(probs.view(-1, 2), pixels, weight=weights, reduction="sum")
        ce = ce / pixels.numel()
        changed = probs.softmax(-1)[..., 1]
        truth = target.flatten(1)
        overlap = (changed * truth).sum(1)
        dice = 1 - ((2 * overlap + 1e-5) / (changed.sum(1) + truth.sum(1) + 1e-5)).mean()
    else:
        raise ValueError(f"Unknown objective {mode!r}")
    return 100 * ce + 100 * dice
