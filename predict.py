"""Write a binary PNG for one unlabeled pair or matching directories of PNGs."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from freqhete.data import check_names, load_rgb, normalize, png_names
from freqhete.profiles import PROFILES
from freqhete.weights import load_model


def files(a, b, output):
    if a.is_file() and b.is_file():
        if output.suffix.lower() != ".png":
            raise ValueError("Choose a .png output file for a single pair")
        pairs = [(a, b, output)]
    elif a.is_dir() and b.is_dir():
        names = png_names(a)
        check_names(names, png_names(b), b)
        if not names:
            raise ValueError(f"No PNG files in {a}")
        pairs = [(a / name, b / name, output / name) for name in sorted(names)]
    else:
        raise ValueError("--a and --b must both be files or both be directories")
    for _, _, target in pairs:
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}. Choose a fresh output path.")
    return pairs


@torch.no_grad()
def predict_pair(model, a, b, device):
    a, b = load_rgb(a), load_rgb(b)
    if a.size != b.size:
        raise ValueError(
            f"Images must be co-registered and equal in size, got {a.size} and {b.size}"
        )
    inputs = [normalize(img).unsqueeze(0).to(device) for img in (a, b)]
    logits = model(*inputs)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite model output")
    return Image.fromarray(logits.argmax(1)[0].byte().cpu().numpy() * 255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--weights", type=Path, help="User-trained SafeTensors file")
    parser.add_argument("--a", type=Path, required=True, help="First image or A directory")
    parser.add_argument("--b", type=Path, required=True, help="Second image or B directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    pairs = files(args.a, args.b, args.output)
    model = load_model(args.profile, args.weights, args.device)
    for a, b, target in pairs:
        result = predict_pair(model, a, b, args.device)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            result.save(f, format="PNG")
    print(f"Wrote {len(pairs)} masks to {args.output}")


if __name__ == "__main__":
    main()
