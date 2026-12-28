"""Higher-capacity multi-channel 1D Residual U-Net for Wi-Fi CSI filtering.

Upgrades over ResUNet1D:
  - Squeeze-and-Excitation (SE) channel attention to down-weight corrupted subcarriers
  - Two residual SE blocks per stage with dilated convolutions for wider receptive field
  - Multi-Head Self-Attention at the bottleneck for long-range breathing & motion cycles
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        s = F.gelu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class ResSEBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.gelu(h + self.skip(x))


class BottleneckAttention1D(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        hn = self.norm1(h)
        attn_out, _ = self.attn(hn, hn, hn, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return h.transpose(1, 2)


class ResUNet1DPro(nn.Module):
    def __init__(self, in_channels: int = 342, base_channels: int = 64, num_heads: int = 8):
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool1d(2)

        self.enc1 = nn.Sequential(ResSEBlock1D(in_channels, c), ResSEBlock1D(c, c))
        self.enc2 = nn.Sequential(ResSEBlock1D(c, c * 2), ResSEBlock1D(c * 2, c * 2))
        self.enc3 = nn.Sequential(ResSEBlock1D(c * 2, c * 4), ResSEBlock1D(c * 4, c * 4, dilation=2))
        self.enc4 = nn.Sequential(ResSEBlock1D(c * 4, c * 8), ResSEBlock1D(c * 8, c * 8, dilation=2))

        self.bottleneck = nn.Sequential(
            ResSEBlock1D(c * 8, c * 8, dilation=2),
            BottleneckAttention1D(c * 8, num_heads=num_heads),
            ResSEBlock1D(c * 8, c * 8),
        )

        self.up4 = nn.ConvTranspose1d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec4 = nn.Sequential(ResSEBlock1D(c * 4 + c * 8, c * 4), ResSEBlock1D(c * 4, c * 4))

        self.up3 = nn.ConvTranspose1d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(ResSEBlock1D(c * 2 + c * 4, c * 2), ResSEBlock1D(c * 2, c * 2))

        self.up2 = nn.ConvTranspose1d(c * 2, c, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(ResSEBlock1D(c + c * 2, c), ResSEBlock1D(c, c))

        self.up1 = nn.ConvTranspose1d(c, c, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(ResSEBlock1D(c + c, c), ResSEBlock1D(c, c))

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
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self._match_len(self.up4(b), e4.size(-1))
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self._match_len(self.up3(d4), e3.size(-1))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self._match_len(self.up2(d3), e2.size(-1))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self._match_len(self.up1(d2), e1.size(-1))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return x - self.head(d1)
