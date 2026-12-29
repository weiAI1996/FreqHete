"""Public model interface for paired, co-registered images."""

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import Decoder
from .encoder import Encoder
from .profiles import PROFILES


class FreqHete(nn.Module):
    """Return two-class logits at input resolution from two normalized BCHW tensors."""

    def __init__(self, profile="xiongan"):
        super().__init__()
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile!r}. Choose one of {list(PROFILES)}")
        self.profile = profile
        config = PROFILES[profile]
        self.encoder_a = Encoder(config if config.style else None)
        self.encoder_b = Encoder()
        self.decoder = Decoder(config)

    def native_logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Return the decoder output before the final resize, as in the speed benchmark."""
        if a.shape != b.shape or a.ndim != 4 or a.shape[1] != 3:
            raise ValueError("Expected two matching tensors of shape [B, 3, H, W]")
        if min(a.shape[-2:]) < 64:
            raise ValueError("Each spatial dimension must be at least 64 pixels")
        features_b = self.encoder_b(b)
        features_a = self.encoder_a(a, features_b)
        return self.decoder(features_a, features_b, a, b)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        logits = self.native_logits(a, b)
        return F.interpolate(logits, size=a.shape[-2:], mode="bilinear", align_corners=True)
