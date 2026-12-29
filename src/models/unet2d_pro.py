"""Upgraded 2D Residual U-Net with physics-informed derivative channels and bottleneck self-attention.

Key upgrades over ResUNet2D:
  1. 3-channel physics-informed input constructed on-the-fly inside forward():
       [raw_csi, time_diff (dx/dt), subcarrier_diff (dx/dc)]
     Highlights AGC spikes, packet-dropout edges, and spatial fan/overlap signatures.
  2. Multi-head self-attention transformer block at the U-Net bottleneck (~11x32 = 352 tokens
     for 90x256 input) for full-window global context across packets and subcarriers.
  3. Residual noise prediction (x - pred_noise), drop-in compatible with all training,
     evaluation, stress-test, and animation scripts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.unet2d import ResSEBlock2D


class BottleneckAttention2D(nn.Module):
    """Lightweight pre-norm Transformer block over flattened (H*W) bottleneck tokens."""

    def __init__(self, channels: int, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        # Ensure num_heads divides channels cleanly
        while channels % num_heads != 0 and num_heads > 1:
            num_heads //= 2
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _pos_embed_2d(h: int, w: int, c: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Parameter-free 2D sinusoidal positional encoding (works for any H, W)."""
        half = c // 2
        dim_h = half // 2
        dim_w = (c - half) // 2
        omega_h = 1.0 / (10000.0 ** (torch.arange(dim_h, device=device, dtype=torch.float32) / max(dim_h, 1)))
        omega_w = 1.0 / (10000.0 ** (torch.arange(dim_w, device=device, dtype=torch.float32) / max(dim_w, 1)))

        yh = torch.arange(h, device=device, dtype=torch.float32)[:, None] * omega_h[None, :]
        xw = torch.arange(w, device=device, dtype=torch.float32)[:, None] * omega_w[None, :]

        pe_h = torch.cat([torch.sin(yh), torch.cos(yh)], dim=-1)  # (h, 2*dim_h)
        pe_w = torch.cat([torch.sin(xw), torch.cos(xw)], dim=-1)  # (w, 2*dim_w)

        pe_h_2d = pe_h[:, None, :].expand(h, w, -1)
        pe_w_2d = pe_w[None, :, :].expand(h, w, -1)
        pe = torch.cat([pe_h_2d, pe_w_2d], dim=-1)
        if pe.shape[-1] < c:
            pe = F.pad(pe, (0, c - pe.shape[-1]))
        return pe.reshape(1, h * w, c).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        pe = self._pos_embed_2d(h, w, c, x.device, x.dtype)
        t = self.norm1(tokens + pe)
        attn_out, _ = self.attn(t, t, t, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class ResUNet2DPro(nn.Module):
    """Physics-informed 2D Residual U-Net with bottleneck global self-attention.

    Input:  (B, in_channels, T)   e.g. (B, 90, 256)
    Output: (B, in_channels, T)   denoised CSI matrix
    """

    def __init__(
        self,
        in_channels: int = 90,
        base_channels: int = 48,
        num_heads: int = 8,
        use_mask_channel: bool = False,
        use_noise_gate: bool = False,
    ):
        super().__init__()
        b = base_channels
        self.use_mask_channel = use_mask_channel
        self.use_noise_gate = use_noise_gate
        in_feats = 4 if use_mask_channel else 3

        # 3-channel input: [raw, dt, dc] (+ optional 4th binary valid-packet/subcarrier mask)
        self.enc1 = ResSEBlock2D(in_feats, b)
        self.enc2 = ResSEBlock2D(b, b * 2)
        self.enc3 = ResSEBlock2D(b * 2, b * 4, dropout=0.05)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck: local ResSE + global self-attention + local ResSE
        self.bn_pre = ResSEBlock2D(b * 4, b * 8, dropout=0.1)
        self.bn_attn = BottleneckAttention2D(b * 8, num_heads=num_heads, dropout=0.1)
        self.bn_post = ResSEBlock2D(b * 8, b * 8, dropout=0.1)

        if use_noise_gate:
            gate_hidden = max(b, 32)
            self.noise_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(b * 8, gate_hidden),
                nn.SiLU(inplace=True),
                nn.Linear(gate_hidden, 1),
                nn.Sigmoid(),
            )
        else:
            self.noise_gate = None

        # Decoder
        self.up3 = nn.Conv2d(b * 8, b * 4, kernel_size=1, bias=False)
        self.dec3 = ResSEBlock2D(b * 8, b * 4)

        self.up2 = nn.Conv2d(b * 4, b * 2, kernel_size=1, bias=False)
        self.dec2 = ResSEBlock2D(b * 4, b * 2)

        self.up1 = nn.Conv2d(b * 2, b, kernel_size=1, bias=False)
        self.dec1 = ResSEBlock2D(b * 2, b)

        self.head = nn.Conv2d(b, 1, kernel_size=1)

    @staticmethod
    def _build_physics_channels(x: torch.Tensor, use_mask_channel: bool = False) -> torch.Tensor:
        """Build [raw, dx/dt, dx/dc] (+ optional binary valid mask) of shape (B, 3|4, C, T)."""
        raw = x.unsqueeze(1)
        dt = F.pad(raw[..., 1:] - raw[..., :-1], (1, 0))
        dc = F.pad(raw[..., 1:, :] - raw[..., :-1, :], (0, 0, 1, 0))
        if use_mask_channel:
            mask = (raw.abs() > 1e-5).to(raw.dtype)
            return torch.cat([raw, dt, dc, mask], dim=1)
        return torch.cat([raw, dt, dc], dim=1)

    @staticmethod
    def _upsample_and_cat(x: torch.Tensor, skip: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = proj(x)
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self._build_physics_channels(x, use_mask_channel=self.use_mask_channel)

        e1 = self.enc1(feats)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        bn = self.bn_pre(self.pool(e3))
        bn = self.bn_attn(bn)
        bn = self.bn_post(bn)

        d3 = self.dec3(self._upsample_and_cat(bn, e3, self.up3))
        d2 = self.dec2(self._upsample_and_cat(d3, e2, self.up2))
        d1 = self.dec1(self._upsample_and_cat(d2, e1, self.up1))

        pred_noise = self.head(d1).squeeze(1)
        if self.noise_gate is not None:
            gate = self.noise_gate(bn).view(-1, 1, 1)
            pred_noise = pred_noise * gate
        return x - pred_noise
