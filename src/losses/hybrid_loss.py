"""Hybrid Time-domain + Multi-Resolution STFT + Correlation + 2D Gradient loss for CSI denoising."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(128, 256, 512)):
        super().__init__()
        self.fft_sizes = fft_sizes

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        b, c, t = pred.shape
        p = pred.reshape(b * c, t)
        y = target.reshape(b * c, t)

        total = pred.new_tensor(0.0)
        valid = 0
        for n_fft in self.fft_sizes:
            if t < n_fft:
                continue
            hop = n_fft // 4
            window = torch.hann_window(n_fft, device=pred.device, dtype=pred.dtype)
            sp = torch.stft(p, n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs()
            sy = torch.stft(y, n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs()
            sc = torch.norm(sy - sp, p="fro") / (torch.norm(sy, p="fro") + 1e-8)
            mag = F.l1_loss(torch.log1p(sp), torch.log1p(sy))
            total = total + sc + mag
            valid += 1
        return total / max(valid, 1)


def pearson_corr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - mean Pearson correlation per sample, computed in float32 for AMP stability."""
    p = pred.float().flatten(1)
    y = target.float().flatten(1)
    p = p - p.mean(dim=1, keepdim=True)
    y = y - y.mean(dim=1, keepdim=True)
    num = (p * y).sum(dim=1)
    den = torch.sqrt((p.pow(2).sum(dim=1) + eps) * (y.pow(2).sum(dim=1) + eps))
    return (1.0 - (num / den).clamp(-1.0, 1.0)).mean()


def gradient_2d_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserve sharp motion edges along both time and subcarrier axes."""
    dt_loss = F.l1_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])
    if pred.dim() >= 3 and pred.size(-2) > 1:
        dc_loss = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
        return 0.5 * (dt_loss + dc_loss)
    return dt_loss


class HybridSignalLoss(nn.Module):
    def __init__(
        self,
        time_weight: float = 1.0,
        stft_weight: float = 0.25,
        corr_weight: float = 0.0,
        grad_weight: float = 0.0,
        mask_weight: float = 0.0,
    ):
        super().__init__()
        self.time_weight = time_weight
        self.stft_weight = stft_weight
        self.corr_weight = corr_weight
        self.grad_weight = grad_weight
        self.mask_weight = mask_weight
        self.stft_loss = MultiResSTFTLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        noisy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.mask_weight > 0.0 and noisy is not None:
            # Up-weight L1 loss on dropped packets and dead subcarrier bands (|noisy| ≈ 0)
            is_missing = (noisy.abs() <= 1e-5).to(pred.dtype)
            w = 1.0 + self.mask_weight * is_missing
            l1 = (w * (pred - target).abs()).mean()
        else:
            l1 = F.l1_loss(pred, target)
        loss = self.time_weight * l1
        if self.stft_weight > 0.0:
            loss = loss + self.stft_weight * self.stft_loss(pred, target)
        if self.corr_weight > 0.0:
            loss = loss + self.corr_weight * pearson_corr_loss(pred, target)
        if self.grad_weight > 0.0:
            loss = loss + self.grad_weight * gradient_2d_loss(pred, target)
        return loss
