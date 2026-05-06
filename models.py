"""
sdm/models.py
-------------
2-D residual encoders for image classification.

Two variants:
  ImageModel     — 3-stage ResNet, ~1.5 M params.
                   Used for CIFAR-10, Fashion MNIST.

  ImageModelDeep — 4-stage ResNet, ~5 M params.
                   Used for CIFAR-100.

Both models expose:
    encode(x) -> h          raw embedding  (B, d_emb)
    forward(x) -> (h, logits)

The embedding h is NOT L2-normalised here; normalisation happens inside
l_sdm() and the NCC probe so the linear head sees the raw embedding.
"""
import torch.nn as nn


class ResBlock2D(nn.Module):
    """Two-layer residual block with BN and ReLU, no downsampling."""
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.net(x) + x)


class ImageModel(nn.Module):
    """
    3-stage residual encoder for 32x32 images, 10-class tasks.

    Architecture:
        3x3 conv(3→64) → BN → ReLU
        ResBlock(64)   → AvgPool(2)          # 32→16
        3x3 conv(64→128) → BN → ReLU
        ResBlock(128)  → AvgPool(2)          # 16→8
        3x3 conv(128→256) → BN → ReLU
        ResBlock(256)
        AdaptiveAvgPool → Flatten
        Linear(256 → d_emb)
        ── head ──
        Linear(d_emb → n_classes)
    """
    def __init__(self, d_emb: int = 128, n_classes: int = 10) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            ResBlock2D(64),  nn.AvgPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            ResBlock2D(128), nn.AvgPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            ResBlock2D(256),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, d_emb))
        self.head = nn.Linear(d_emb, n_classes)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h)


class ImageModelDeep(nn.Module):
    """
    4-stage residual encoder for 64x64 images, 100/200-class tasks.

    Architecture:
        3x3 conv(3→64) → BN → ReLU
        ResBlock(64)   → AvgPool(2)          # 64→32
        3x3 conv(64→128) → BN → ReLU
        ResBlock(128)  → AvgPool(2)          # 32→16
        3x3 conv(128→256) → BN → ReLU
        ResBlock(256)  → AvgPool(2)          # 16→8
        3x3 conv(256→512) → BN → ReLU
        ResBlock(512)                        # no pool; let GAP handle it
        AdaptiveAvgPool → Flatten
        Linear(512 → d_emb)
        ── head ──
        Linear(d_emb → n_classes)
    """
    def __init__(self, d_emb: int = 256, n_classes: int = 100) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            ResBlock2D(64),  nn.AvgPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            ResBlock2D(128), nn.AvgPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            ResBlock2D(256), nn.AvgPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            ResBlock2D(512),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, d_emb))
        self.head = nn.Linear(d_emb, n_classes)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h)


def build_model(ds_name: str, cfg: dict):
    """
    Return the appropriate model for a given dataset config.
    Uses ImageModelDeep for CIFAR-100 and Tiny ImageNet.
    """
    if ds_name in ('cifar100'):
        return ImageModelDeep(cfg['D_EMB'], cfg['N_CLASSES'])
    return ImageModel(cfg['D_EMB'], cfg['N_CLASSES'])
