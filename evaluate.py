"""Evaluate one checkpoint or a full ablation table on paired PNG images."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from freqhete.data import PairedDataset
from freqhete.engine import evaluate, write_counts
from freqhete.metrics import scores
from freqhete.profiles import PROFILES, ROOT, weight_path
from freqhete.weights import load_model, sha256

GROUPS = {
    "components": ["baseline", "style-only", "interaction-only", "xiongan"],
    "frequency": [name for name, cfg in PROFILES.items() if cfg.controlled],
}


def compare(report, reference, environment="torch110"):
    """Separate agreement with the release run from agreement with the paper."""
    counts = reference["counts" if environment == "torch110" else "torch291_counts"]
    expected = scores([counts[k] for k in ("tn", "fp", "fn", "tp")])
    observed = {k: round(100 * v, 2) for k, v in report["metrics"].items()}
    printed = reference["paper_percent"]
    return {
        "reference_environment": environment,
        "measured_percent": observed,
        "same_pairs": report["pairs"] == reference["pairs"],
        "same_counts": report["counts"] == counts,
        "matches_release_percent": all(
            observed[k] == round(100 * v, 2) for k, v in expected.items()
        ),
        "paper_percent": printed,
        "paper_differences_pp": {
            k: round(observed[k] - value, 2) for k, value in printed.items() if observed[k] != value
        },
    }


def run(name, args, dataset, device):
    config = PROFILES[name]
    batch_size = args.batch_size or config.eval_batch_size
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=args.workers, shuffle=False)
    model = load_model(name, args.weights, device=device, verify=args.verify)
    out = args.output_dir / name if args.output_dir else None
    masks = out / "masks" if args.save_masks else None
    report, rows = evaluate(
        model, loader, device, mask_dir=masks, expected_size=config.size if args.verify else None
    )
    report.update(
        profile=name,
        dataset=config.dataset,
        split=args.split,
        batch_size=batch_size,
        torch_version=str(torch.__version__),
        device=str(device),
        weights_sha256=sha256(args.weights or weight_path(name)),
    )
    passed = True
    if args.verify:
        references = json.loads((ROOT / "results" / "reference.json").read_text())
        check = compare(report, references[name], args.reference)
        report["verification"] = check
        passed = check["same_pairs"] and check["matches_release_percent"]
        if args.exact_counts:
            passed = passed and check["same_counts"]
        if args.require_paper:
            passed = passed and not check["paper_differences_pp"]
    encoded = json.dumps(report, indent=2)
    print(encoded, flush=True)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(encoded + "\n", encoding="utf-8")
        write_counts(out / "per_tile.csv", rows)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=[*PROFILES, *GROUPS])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val", "train"), default="test")
    parser.add_argument(
        "--weights", type=Path, help="User-trained SafeTensors file for one profile"
    )
    parser.add_argument("--batch-size", type=int, help="Defaults to 1, or 4 for Table 4")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--output-dir", type=Path, help="Write <profile>/metrics.json and per_tile.csv"
    )
    parser.add_argument(
        "--save-masks", action="store_true", help="Also save binary PNGs under masks/"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check release hash, split, sizes and measured percentages",
    )
    parser.add_argument(
        "--reference",
        choices=("torch110", "torch291"),
        default="torch110",
        help="Select an archived environment for the release comparison",
    )
    parser.add_argument(
        "--exact-counts",
        action="store_true",
        help="Also require the exact pooled confusion matrix (implies --verify)",
    )
    parser.add_argument(
        "--require-paper",
        action="store_true",
        help="Fail on any printed paper metric difference (implies --verify)",
    )
    args = parser.parse_args()
    args.verify = args.verify or args.exact_counts or args.require_paper
    if args.verify and args.split == "train":
        parser.error("--verify requires the evaluation split")
    if args.weights and args.profile in GROUPS:
        parser.error("--weights requires a single model profile")
    if args.save_masks and not args.output_dir:
        parser.error("--save-masks requires --output-dir")
    if args.workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("Use a positive batch size and a nonnegative worker count")

    profiles = GROUPS.get(args.profile, [args.profile])
    if args.output_dir:
        for name in profiles:
            dest = args.output_dir / name
            if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
                parser.error(f"Choose a fresh output directory. {dest} is already in use.")
    dataset = PairedDataset(
        args.data_root, PROFILES[profiles[0]].dataset, args.split, verify=args.verify
    )
    device = torch.device(args.device)
    failed = []
    for name in profiles:
        if not run(name, args, dataset, device):
            failed.append(name)
    if failed:
        raise SystemExit(
            f"Verification failed for {', '.join(failed)}. See verification fields above."
        )


if __name__ == "__main__":
    main()
