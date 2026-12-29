"""Frequency interaction, multiscale projection and the binary segmentation head."""

import torch
from torch import nn
from torch.nn import functional as F


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class MixFFN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels, 1)
        self.pe_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.fc2 = nn.Conv2d(channels, channels, 1)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        y = self.fc2(F.gelu(self.pe_conv(self.fc1(x))))
        return x + self.dropout(y)


def swap_spectra(a, b):
    """Pair the phase of each stream with the magnitude of its counterpart."""
    fa, fb = torch.fft.fft2(a), torch.fft.fft2(b)
    ab = torch.fft.ifft2(fb.abs() * torch.exp(1j * fa.angle())).real
    ba = torch.fft.ifft2(fa.abs() * torch.exp(1j * fb.angle())).real
    return ab, ba


class EdgeDetector(nn.Module):
    """Compute directional responses and learn their pixel-wise weights."""

    def __init__(self):
        super().__init__()
        kernels = {
            "sobel_x": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            "sobel_y": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            "canny_x": [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
            "canny_y": [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
            "laplacian": [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
        }
        for name, values in kernels.items():
            kernel = torch.tensor(values, dtype=torch.float32).view(1, 1, 3, 3)
            self.register_buffer(name, kernel.repeat(3, 1, 1, 1))
        self.weight_conv = nn.Sequential(
            nn.Conv2d(5, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 5, 3, padding=1),
            nn.Softmax(dim=1),
        )
        self.fusion_conv = nn.Conv2d(5, 1, 1)

    def forward(self, image):
        gray = 0.299 * image[:, :1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        gray = gray.expand(-1, 3, -1, -1)

        def response(kernel):
            return F.conv2d(gray, kernel, padding=1, groups=3)

        sx, sy = response(self.sobel_x), response(self.sobel_y)
        cx, cy = response(self.canny_x), response(self.canny_y)
        features = [
            torch.sqrt(sx**2 + sy**2 + 1e-8),
            torch.sqrt(cx**2 + cy**2 + 1e-8),
            response(self.laplacian).abs(),
            sx,
            sy,
        ]
        edges = torch.stack([feature.mean(1) for feature in features], dim=1)
        return self.fusion_conv(edges * self.weight_conv(edges))


class GeometryInteraction(nn.Module):
    """Edge-conditioned exchange used by HTCD and the frequency ablations."""

    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(64, 4, dropout=0.1, batch_first=True)
        self.geo_proj = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 64, 1),
            nn.BatchNorm2d(64),
        )
        self.freq_enhance = nn.Sequential(
            nn.Conv2d(64, 64, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 1),
        )
        self.layer_norm = nn.LayerNorm(64)
        self.edge_detector = EdgeDetector()

    def forward(self, a, b, image_a, image_b):
        batch, channels, height, width = a.shape
        edges_a = resize(self.edge_detector(image_a), (height, width))
        edges_b = resize(self.edge_detector(image_b), (height, width))
        ab, ba = swap_spectra(a, b)
        ab = self.freq_enhance(ab)
        ba = self.freq_enhance(ba)
        geom_a, geom_b = self.geo_proj(edges_a), self.geo_proj(edges_b)
        ab, ba = ab + geom_b, ba + geom_a

        query = ab.flatten(2).transpose(1, 2)
        pooled = F.adaptive_avg_pool2d(ba, (height // 4, width // 4))
        context = pooled.flatten(2).transpose(1, 2)
        attended, _ = self.attn(query, context, context)
        attended = attended.transpose(1, 2).reshape(batch, channels, height, width)
        combined = self.fusion_conv(torch.cat([ab, attended], dim=1)) + a
        normalized = self.layer_norm(combined.flatten(2).transpose(1, 2))
        return normalized.transpose(1, 2).reshape(batch, channels, height, width)


class Decoder(nn.Module):
    def __init__(self, profile):
        super().__init__()
        self.profile = profile
        # Both streams reuse the same four projections, then fuse independently.
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, 128, 1), nn.BatchNorm2d(128), nn.ReLU())
            for c in (64, 128, 256, 512)
        )
        self.fusion_a = nn.Sequential(nn.Conv2d(512, 64, 1), nn.BatchNorm2d(64))
        self.fusion_b = nn.Sequential(nn.Conv2d(512, 64, 1), nn.BatchNorm2d(64))
        if profile.enhanced:
            self.geometry = GeometryInteraction()
        if profile.interaction:
            self.discriminator = MixFFN(128)
            self.attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(256, 16, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 256, 1),
                nn.Sigmoid(),
            )
        inputs = 256 if profile.interaction else 128
        self.fusion = nn.Sequential(nn.Conv2d(inputs, 128, 1), nn.GELU())
        self.refine = MixFFN(128)
        self.dropout = nn.Dropout2d(0.1)
        self.classifier = nn.Conv2d(128, 2, 1)

    def project(self, features, fusion):
        size = features[0].shape[-2:]
        levels = [resize(layer(x), size) for layer, x in zip(self.projections, features)]
        return fusion(torch.cat(levels, dim=1))

    def forward(self, features_a, features_b, image_a, image_b):
        a = self.project(features_a, self.fusion_a)
        b = self.project(features_b, self.fusion_b)
        combined = torch.cat((a, b), dim=1)
        if self.profile.interaction:
            if self.profile.enhanced:
                exchange = self.geometry(a, b, image_a, image_b)
                # This variant feeds its single fused map to both stream slots.
                swapped = torch.cat((exchange, exchange), dim=1)
            else:
                swapped = torch.cat(swap_spectra(a, b), dim=1)
            combined = torch.cat((self.discriminator(combined), self.discriminator(swapped)), dim=1)
            combined = combined * self.attention(combined)
        out = self.refine(self.fusion(combined))
        return self.classifier(self.dropout(out))
