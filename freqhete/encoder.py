"""Independent ResNet-18 encoders with a three-convolution stem."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = conv3x3(cin, cout, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = conv3x3(cout, cout)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = nn.Identity()
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(y)) + self.downsample(x), inplace=True)


def filter_spectrum(x, profile):
    """Filter the final two axes. Radii follow the training-time grid convention."""
    if profile.band == "full":
        return x
    h, w = x.shape[-2:]
    y = torch.arange(h, device=x.device, dtype=x.dtype)[:, None] - h / 2
    z = torch.arange(w, device=x.device, dtype=x.dtype)[None, :] - w / 2
    r = profile.radius
    if profile.shape == "square":
        mask = (y >= -r * h) & (y < r * h) & (z >= -r * w) & (z < r * w)
        if profile.band == "high":
            mask = ~mask
    else:
        d2 = (y / (h / 2)) ** 2 + (z / (w / 2)) ** 2
        if profile.band == "mid":
            mask = (d2 > 0.25**2) & (d2 <= r**2)
        elif profile.shape == "circle":
            mask = d2 <= r**2
        else:
            mask = torch.exp(-d2 / (2 * r**2))
    spectrum = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    filtered = torch.fft.ifftshift(spectrum * mask.to(x.dtype), dim=(-2, -1))
    return torch.fft.ifft2(filtered).real


def statistics(x):
    return x.mean(dim=(-2, -1), keepdim=True), x.std(dim=(-2, -1), keepdim=True) + 1e-5


class StyleEmbedding(nn.Module):
    """Match each content channel to the corresponding style statistics."""

    def forward(self, content, style):
        # Keep the reduction layout of the XiongAn checkpoint.
        b, c = content.shape[:2]

        def stats(tensor):
            flat = tensor.reshape(b * c, -1)
            mean = flat.mean(1).view(b, c, 1, 1)
            std = flat.std(1).view(b, c, 1, 1)
            return mean, std + 1e-5

        mean, std = stats(content)
        target_mean, target_std = stats(style)
        return (content - mean) / std * target_std + target_mean


class MultiScaleStyleEmbedding(nn.Module):
    """The HTCD and controlled experiments also learn channel and spatial gates."""

    def __init__(self, channels):
        super().__init__()
        self.style_weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.multi_scale_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial_attention = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())

    def forward(self, content, style):
        h, w = content.shape[-2:]
        mean, std = statistics(content)
        target_mean, target_std = statistics(style)
        for scale in (2, 4, 8):
            if min(h, w) >= scale:
                pooled = F.adaptive_avg_pool2d(style, (h // scale, w // scale))
                pooled = F.interpolate(pooled, (h, w), mode="bilinear", align_corners=False)
                scale_mean, scale_std = statistics(pooled)
                target_mean = target_mean + (1 / 3) * scale_mean
                target_std = target_std + (1 / 3) * scale_std
        gate = F.adaptive_avg_pool2d(self.multi_scale_conv(style), 1)
        stylized = (content - mean) / std * (target_std * gate * self.style_weight)
        stylized = stylized + target_mean * gate * self.style_weight
        features = torch.cat((stylized.mean(1, True), stylized.max(1, True).values), dim=1)
        alpha = self.spatial_attention(features)
        return stylized * alpha + content * (1 - alpha)


class Encoder(nn.Module):
    """The B branch runs first. The A branch optionally takes its four style maps."""

    def __init__(self, style_profile=None):
        super().__init__()
        self.profile = style_profile
        self.conv1, self.bn1 = conv3x3(3, 64, 2), nn.BatchNorm2d(64)
        self.conv2, self.bn2 = conv3x3(64, 64), nn.BatchNorm2d(64)
        self.conv3, self.bn3 = conv3x3(64, 128), nn.BatchNorm2d(128)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = nn.Sequential(BasicBlock(128, 64), BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
        if style_profile is not None:
            self.embedding = nn.ModuleList(
                MultiScaleStyleEmbedding(c) if style_profile.enhanced else StyleEmbedding()
                for c in (64, 128, 256, 512)
            )
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                kh, kw = layer.kernel_size
                nn.init.normal_(layer.weight, std=math.sqrt(2 / (kh * kw * layer.out_channels)))

    def forward(self, x, styles=None):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        x = self.maxpool(F.relu(self.bn3(self.conv3(x)), inplace=True))
        features = []
        for i, block in enumerate((self.layer1, self.layer2, self.layer3, self.layer4)):
            x = block(x)
            if self.profile is not None:
                x = self.embedding[i](filter_spectrum(x, self.profile), styles[i])
            features.append(x)
        return features
