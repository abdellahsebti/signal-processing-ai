"""Multi-channel 1D Residual U-Net for signal denoising & Wi-Fi CSI filtering.

Input shape:  (B, C, T)   -- works for C=1 generic signals or C=subcarriers*antennas CSI
Output shape: (B, C, T)   -- predicts the clean signal (or residual noise removed)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class ResUNet1D(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 32):
        super().__init__()
        c = base_channels

        # Encoder
        self.enc1 = ResBlock1D(in_channels, c)
        self.enc2 = ResBlock1D(c, c * 2)
        self.enc3 = ResBlock1D(c * 2, c * 4)
        self.enc4 = ResBlock1D(c * 4, c * 8)

        self.pool = nn.MaxPool1d(2)

        # Bottleneck
        self.bottleneck = ResBlock1D(c * 8, c * 8)

        # Decoder
        self.up4 = nn.ConvTranspose1d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec4 = ResBlock1D(c * 4 + c * 8, c * 4)

        self.up3 = nn.ConvTranspose1d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec3 = ResBlock1D(c * 2 + c * 4, c * 2)

        self.up2 = nn.ConvTranspose1d(c * 2, c, kernel_size=2, stride=2)
        self.dec2 = ResBlock1D(c + c * 2, c)

        self.up1 = nn.ConvTranspose1d(c, c, kernel_size=2, stride=2)
        self.dec1 = ResBlock1D(c + c, c)

        # Predict residual correction so training starts near identity
        self.head = nn.Conv1d(c, in_channels, kernel_size=1)

    @staticmethod
    def _match_len(x: torch.Tensor, target_len: int) -> torch.Tensor:
        diff = target_len - x.size(-1)
        if diff > 0:
            x = F.pad(x, (0, diff))
        elif diff < 0:
            x = x[..., :target_len]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)               # (B, c, T)
        e2 = self.enc2(self.pool(e1))   # (B, 2c, T/2)
        e3 = self.enc3(self.pool(e2))   # (B, 4c, T/4)
        e4 = self.enc4(self.pool(e3))   # (B, 8c, T/8)

        b = self.bottleneck(self.pool(e4))  # (B, 8c, T/16)

        d4 = self._match_len(self.up4(b), e4.size(-1))
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self._match_len(self.up3(d4), e3.size(-1))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self._match_len(self.up2(d3), e2.size(-1))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self._match_len(self.up1(d2), e1.size(-1))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        # Residual learning: clean = noisy - predicted_noise
        return x - self.head(d1)
