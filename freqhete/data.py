"""PNG pairs, deterministic split selection and aligned training transforms."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from .profiles import ROOT


def manifest(dataset, split):
    key = "test" if split == "val" else split
    path = ROOT / "splits" / f"{dataset}-{key}.txt"
    names = path.read_text().splitlines()
    if (
        not names
        or len(set(names)) != len(names)
        or any(not name.endswith(".png") or Path(name).name != name for name in names)
    ):
        raise ValueError(f"Invalid or duplicated image names in {path}")
    return names


def load_rgb(path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(
                f"Expected an 8-bit, three-channel RGB file at {path}, got {image.mode}"
            )
        return image.copy()


def load_label(path):
    with Image.open(path) as image:
        if image.mode not in ("L", "1", "P"):
            raise ValueError(f"Expected a single-channel binary mask at {path}")
        mask = np.array(image, dtype=np.uint8)
    if not ((mask <= 1).all() or ((mask == 0) | (mask == 255)).all()):
        raise ValueError(f"Mask values must be 0/1 or 0/255 at {path}")
    return Image.fromarray((mask > 0).astype(np.uint8))


def normalize(image):
    """Both sensors use the same channel order and scaling as the checkpoints."""
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()
    return pixels.float().div_(255).sub_(0.5).div_(0.5)


def augment(a, b, label, size):
    """Apply a shared flip, scale and crop, then blur the two input images."""
    images = [a, b, label]
    for flip in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
        if random.random() > 0.5:
            images = [image.transpose(flip) for image in images]
    scaled = round(size * (1 + 0.2 * random.random()))
    x, y = random.randrange(scaled - size + 1), random.randrange(scaled - size + 1)
    box = (x, y, x + size, y + size)
    methods = [Image.Resampling.BICUBIC, Image.Resampling.BICUBIC, Image.Resampling.NEAREST]
    a, b, label = [
        image.resize((scaled, scaled), method).crop(box) for image, method in zip(images, methods)
    ]
    blur = ImageFilter.GaussianBlur(radius=random.random())
    return a.filter(blur), b.filter(blur), label


def copy_paste(target, source):
    """Paste both observations using exactly the same changed pixels."""
    mask = source[2].point(lambda value: 255 if value else 0)
    return tuple(Image.composite(src, dst, mask) for src, dst in zip(source, target))


def png_names(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing image directory {folder}")
    return {f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".png"}


def check_names(expected, actual, location):
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    if missing or extra:
        raise ValueError(
            f"Image list mismatch at {location}. Missing {len(missing)} {sorted(missing)[:3]}, "
            f"extra {len(extra)} {sorted(extra)[:3]}"
        )


class PairedDataset(Dataset):
    """Read split/A, split/B and split/label or select a manifest from flat folders."""

    def __init__(self, root, dataset, split, *, train_size=None, paste_prob=0.0, verify=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split {split!r}")
        if split != "train" and (train_size is not None or paste_prob):
            raise ValueError("Augmentation is only supported for training data")
        if not 0 <= paste_prob <= 1:
            raise ValueError("Copy-Paste probability must be in [0, 1]")
        self.train_size = train_size
        self.paste_prob = paste_prob
        root = Path(root)
        if (root / split).is_dir():
            self.folder = root / split
            names = png_names(self.folder / "A")
            for part in ("B", "label"):
                check_names(names, png_names(self.folder / part), self.folder / part)
            if verify:
                self.names = manifest(dataset, split)
                check_names(self.names, names, self.folder)
            else:
                self.names = sorted(names)
        else:
            self.folder = root
            self.names = manifest(dataset, split)
            for part in ("A", "B", "label"):
                available = png_names(root / part)
                check_names(self.names, available.intersection(self.names), root / part)
        if not self.names:
            raise ValueError(f"No PNG pairs in {self.folder}")
        if paste_prob:
            self.positive = [
                name for name in self.names if load_label(self.folder / "label" / name).getbbox()
            ]
            if not self.positive:
                raise ValueError("Copy-Paste needs at least one training tile with a change")

    def __len__(self):
        return len(self.names)

    def _load(self, name):
        a = load_rgb(self.folder / "A" / name)
        b = load_rgb(self.folder / "B" / name)
        label = load_label(self.folder / "label" / name)
        if a.size != b.size or a.size != label.size:
            raise ValueError(f"Image and mask sizes differ for {name}")
        return a, b, label

    def __getitem__(self, index):
        name = self.names[index]
        triple = self._load(name)
        if self.paste_prob and random.random() < self.paste_prob:
            triple = copy_paste(triple, self._load(random.choice(self.positive)))
        if self.train_size is not None:
            triple = augment(*triple, self.train_size)
        a, b, label = triple
        return normalize(a), normalize(b), torch.from_numpy(np.array(label)), name
