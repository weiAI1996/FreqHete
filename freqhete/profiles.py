"""Each checkpoint has a fixed architecture, spectral filter and dataset."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Profile:
    dataset: str = "xiongan"
    style: bool = True
    interaction: bool = True
    enhanced: bool = False
    band: str = "low"
    shape: str = "square"
    radius: float = 0.25
    controlled: bool = False

    @property
    def size(self):
        return 256 if self.dataset == "htcd" else 512

    @property
    def eval_batch_size(self):
        return 4 if self.controlled else 1


def _controlled(**settings):
    return Profile(enhanced=True, controlled=True, **settings)


PROFILES = {
    "xiongan": Profile(),
    "htcd": Profile(dataset="htcd", enhanced=True),
    "baseline": Profile(style=False, interaction=False),
    "style-only": Profile(interaction=False),
    "interaction-only": Profile(style=False),
    "freq-low": _controlled(),
    "freq-high": _controlled(band="high"),
    "freq-mid": _controlled(band="mid", shape="circle", radius=0.5),
    "freq-full": _controlled(band="full"),
    "freq-r010": _controlled(radius=0.10),
    "freq-r040": _controlled(radius=0.40),
    "freq-circle": _controlled(shape="circle", radius=0.56),
    "freq-gaussian": _controlled(shape="gaussian", radius=0.405),
}


def weight_path(profile):
    return ROOT / "weights" / f"freqhete-{profile}.safetensors"
