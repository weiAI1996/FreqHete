"""Crop already registered scenes by manifest coordinates or verify local tiles."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from freqhete.data import PairedDataset, load_label, load_rgb, manifest
from freqhete.profiles import PROFILES, ROOT


def coordinates(name):
    scene, row, col = Path(name).stem.rsplit("_", 2)
    return scene, int(row), int(col)


def read_triple(folder, name):
    a = load_rgb(folder / "A" / name)
    b = load_rgb(folder / "B" / name)
    label = load_label(folder / "label" / name).point(lambda value: value * 255)
    if a.size != b.size or a.size != label.size:
        raise ValueError(f"Mismatched dimensions at {name}. Supply co-registered inputs.")
    return a, b, label


def crop_scenes(scenes, destination, names, size):
    """Read one scene at a time and produce flat A/B/label folders."""
    grouped = defaultdict(list)
    for name in names:
        scene, row, col = coordinates(name)
        grouped[scene].append((name, row, col))
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Choose a new or empty destination, got {destination}")
    for part in ("A", "B", "label"):
        (destination / part).mkdir(parents=True, exist_ok=True)
    for scene, tiles in sorted(grouped.items()):
        triple = read_triple(scenes, scene + ".png")
        width, height = triple[0].size
        for name, row, col in tiles:
            if min(row, col) < 0 or col + size > width or row + size > height:
                raise ValueError(f"{name} falls outside the supplied scene ({width} x {height})")
            box = (col, row, col + size, row + size)
            for part, image in zip(("A", "B", "label"), triple):
                with (destination / part / name).open("xb") as f:
                    image.crop(box).save(f, format="PNG", compress_level=1)


def scan(dataset, size, overlap=False):
    """Hash decoded pixels so lossless PNG re-encoding does not change the digest."""
    digest = hashlib.sha256()
    blocks = {}
    for name in sorted(dataset.names):
        triple = read_triple(dataset.folder, name)
        if triple[0].size != (size, size):
            raise ValueError(f"Unexpected tile size for {name}")
        for part, image in zip(("A", "B", "label"), triple):
            digest.update(f"{part}/{name}\n".encode())
            digest.update(image.tobytes())
        if overlap:
            scene, row, col = coordinates(name)
            step = size // 2
            for dy in (0, step):
                for dx in (0, step):
                    box = (dx, dy, dx + step, dy + step)
                    key = scene, row + dy, col + dx
                    pixels = b"".join(image.crop(box).tobytes() for image in triple)
                    code = hashlib.sha256(pixels).digest()
                    if blocks.setdefault(key, code) != code:
                        raise ValueError(f"Inconsistent overlapping imagery at {key}")
    return digest.hexdigest(), blocks


def overlap_report(training, evaluation, names, size):
    common = {key for key in evaluation if training.get(key) == evaluation[key]}
    step = size // 2
    histogram = [0] * 5
    for name in names:
        scene, row, col = coordinates(name)
        shared = sum((scene, row + dy, col + dx) in common for dy in (0, step) for dx in (0, step))
        histogram[shared] += 1
    return {
        "quadrant_size": step,
        "unique_test_quadrants": len(evaluation),
        "unique_quadrants_also_in_train": len(common),
        "test_tiles_by_number_of_shared_quadrants_0_to_4": histogram,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("xiongan", "htcd"), required=True)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Tile root to verify or create"
    )
    parser.add_argument(
        "--scenes", type=Path, help="First extract tiles from these registered scenes"
    )
    parser.add_argument("--split", choices=("train", "val", "test", "both"), default="both")
    parser.add_argument(
        "--overlap", action="store_true", help="Compare train/test quadrants by location and pixels"
    )
    args = parser.parse_args()
    if args.overlap and args.split != "both":
        parser.error("--overlap requires --split both")
    splits = ["train", "test"] if args.split == "both" else [args.split]
    size = PROFILES[args.dataset].size
    if args.scenes:
        names = [n for split in splits for n in manifest(args.dataset, split)]
        crop_scenes(args.scenes, args.data_root, names, size)

    checksums = json.loads((ROOT / "splits" / "checksums.json").read_text())[args.dataset]
    report = {}
    blocks = {}
    for split in splits:
        data = PairedDataset(args.data_root, args.dataset, split, verify=True)
        digest, blocks[split] = scan(data, size, args.overlap)
        expected = checksums["test" if split == "val" else split]
        report[split] = {"pairs": len(data), "sha256": digest, "match": digest == expected}
    if args.overlap:
        report["overlap"] = overlap_report(
            blocks["train"], blocks["test"], manifest(args.dataset, "test"), size
        )
    print(json.dumps(report, indent=2))
    if not all(report[split]["match"] for split in splits):
        raise SystemExit("Decoded pixels differ from the reference data")


if __name__ == "__main__":
    main()
