"""2D Residual U-Net with Squeeze-and-Excitation (SE) for Wi-Fi CSI filtering.

Treats each CSI matrix (subcarriers x time) as a 2D image (B, 1, C, T) so
convolutions learn joint subcarrier-time structure (e.g. vertical broadband
burst spikes vs. coherent diagonal/horizontal Doppler motion bands).

Accepts and returns (B, C, T) tensors so it is a drop-in replacement for
ResUNet1D and ResUNet1DPro inside train_csi.py and visualize_before_after.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock2D(nn.Module):
    """Channel attention for 2D feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        return x * w


class ResSEBlock2D(nn.Module):
    """Two 3x3 Conv2d layers + GroupNorm + SiLU + SE attention + residual skip."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        groups = min(8, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.se = SEBlock2D(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.skip(x))


class ResUNet2D(nn.Module):
    """2D Residual U-Net predicting additive noise/drift/spikes to subtract.

    Input:  (B, in_channels, T)   e.g. (B, 90, 256)
    Output: (B, in_channels, T)   denoised CSI matrix
    """

    def __init__(self, in_channels: int = 90, base_channels: int = 32):
        super().__init__()
        b = base_channels

        # Encoder
        self.enc1 = ResSEBlock2D(1, b)
        self.enc2 = ResSEBlock2D(b, b * 2)
        self.enc3 = ResSEBlock2D(b * 2, b * 4, dropout=0.05)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResSEBlock2D(b * 4, b * 8, dropout=0.1),
            ResSEBlock2D(b * 8, b * 8, dropout=0.1),
        )

        # Decoder (upsample via bilinear + conv avoids checkerboard artifacts and odd-size mismatches)
        self.up3 = nn.Conv2d(b * 8, b * 4, kernel_size=1, bias=False)
        self.dec3 = ResSEBlock2D(b * 8, b * 4)

        self.up2 = nn.Conv2d(b * 4, b * 2, kernel_size=1, bias=False)
        self.dec2 = ResSEBlock2D(b * 4, b * 2)

        self.up1 = nn.Conv2d(b * 2, b, kernel_size=1, bias=False)
        self.dec1 = ResSEBlock2D(b * 2, b)

        # Noise residual prediction head
        self.head = nn.Conv2d(b, 1, kernel_size=1)

    @staticmethod
    def _upsample_and_cat(x: torch.Tensor, skip: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = proj(x)
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, T) -> (B, 1, C, T)
        img = x.unsqueeze(1)

        e1 = self.enc1(img)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        bn = self.bottleneck(self.pool(e3))

        d3 = self.dec3(self._upsample_and_cat(bn, e3, self.up3))
        d2 = self.dec2(self._upsample_and_cat(d3, e2, self.up2))
        d1 = self.dec1(self._upsample_and_cat(d2, e1, self.up1))

        pred_noise = self.head(d1).squeeze(1)
        return x - pred_noise
