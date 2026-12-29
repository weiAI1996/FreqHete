"""Model I/O. Release files include a profile tag and have published hashes."""

import hashlib
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from .model import FreqHete
from .profiles import ROOT, weight_path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_hash(profile):
    expected_name = weight_path(profile).name
    for line in (ROOT / "weights" / "SHA256SUMS").read_text().splitlines():
        checksum, filename = line.split()
        if filename == expected_name:
            return checksum
    raise ValueError(f"No published checksum for {profile!r}")


def save_weights(model, path, epoch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.tmp")
    metadata = {"format": "freqhete-v1", "profile": model.profile, "epoch": str(epoch)}
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(tmp), metadata=metadata)
    tmp.replace(path)


def load_model(profile, path=None, device="cpu", verify=False):
    """Load a release or a user-trained checkpoint and switch to evaluation mode."""
    source = weight_path(profile) if path is None else Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint {source}. See weights/README.md or pass --weights."
        )
    if path is None or verify:
        if sha256(source) != release_hash(profile):
            raise ValueError(f"SHA-256 mismatch for the {profile} release at {source}")
    with safe_open(str(source), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != "freqhete-v1" or meta.get("profile") != profile:
            raise ValueError(f"Expected FreqHete profile {profile!r}, got {meta.get('profile')!r}")
        state = {k: f.get_tensor(k) for k in f.keys()}
    model = FreqHete(profile)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
