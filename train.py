"""Train FreqHete on paired tiles. See docs/training.md for the archived recipes."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from freqhete import FreqHete, PROFILES
from freqhete.data import PairedDataset
from freqhete.engine import evaluate
from freqhete.training import defaults, load_backbone, objective
from freqhete.weights import save_weights


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-split", default="val", choices=("val", "test"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--schedule", choices=("cosine", "linear"), default="cosine")
    parser.add_argument("--objective", choices=("archive", "paper"), default="archive")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int)
    parser.add_argument("--paste-prob", type=float)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--backbone", type=Path, help="Deep-stem ResNet-18 ImageNet checkpoint")
    init.add_argument(
        "--from-scratch", action="store_true", help="Explicitly skip pretrained initialization"
    )
    args = parser.parse_args()
    preset = defaults(args.profile)
    for key in ("lr", "epochs", "paste_prob"):
        if getattr(args, key) is None:
            setattr(args, key, preset[key])
    if preset["pretrained"] and not (args.backbone or args.from_scratch):
        parser.error("This recipe uses --backbone. Supply a file or choose --from-scratch.")
    if args.val_batch_size is None:
        args.val_batch_size = PROFILES[args.profile].eval_batch_size
    if min(args.batch_size, args.val_batch_size, args.epochs, args.lr) <= 0 or args.workers < 0:
        parser.error("Check the batch sizes, epochs, learning rate and worker count")
    if not 0 <= args.paste_prob <= 1 or args.weight_decay < 0:
        parser.error("Expected 0 <= paste-prob <= 1 and weight-decay >= 0")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a new or empty output directory")
    return args


def train_epoch(model, loader, device, optimizer, mode):
    model.train()
    total = 0.0
    for a, b, masks, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(a.to(device), b.to(device))
        loss = objective(logits, masks.to(device, dtype=torch.long), mode)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    args = parse_args()
    config = PROFILES[args.profile]
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_data = PairedDataset(
        args.data_root, config.dataset, "train", train_size=config.size, paste_prob=args.paste_prob
    )
    valid_data = PairedDataset(args.data_root, config.dataset, args.val_split)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
    )
    valid_loader = DataLoader(valid_data, batch_size=args.val_batch_size, num_workers=args.workers)
    if not len(train_loader):
        raise ValueError("Training split is smaller than one batch")
    model = FreqHete(args.profile)
    if args.backbone:
        load_backbone(model, args.backbone)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1 - e / args.epochs)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(vars(args), default=str, indent=2)
    (out / "config.json").write_text(config_json + "\n", encoding="utf-8")
    print(config_json, flush=True)
    best = -1.0
    with (out / "history.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(args.epochs):
            lr = optimizer.param_groups[0]["lr"]
            loss = train_epoch(model, train_loader, device, optimizer, args.objective)
            scheduler.step()
            report, _ = evaluate(model, valid_loader, device)
            iou = report["metrics"]["iou"]
            if iou > best:
                best = iou
                save_weights(model, out / "best.safetensors", epoch)
            record = dict(epoch=epoch, lr=lr, loss=loss, best_iou=best, validation=report)
            line = json.dumps(record)
            print(line, file=log, flush=True)
            print(line, flush=True)
    save_weights(model, out / "last.safetensors", args.epochs - 1)


if __name__ == "__main__":
    main()
