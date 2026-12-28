"""Hybrid Time-domain + Multi-Resolution STFT loss for signal denoising."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(128, 256, 512)):
        super().__init__()
        self.fft_sizes = fft_sizes

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Flatten (B, C, T) -> (B*C, T) for torch.stft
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
            # Spectral convergence + log magnitude L1
            sc = torch.norm(sy - sp, p="fro") / (torch.norm(sy, p="fro") + 1e-8)
            mag = F.l1_loss(torch.log1p(sp), torch.log1p(sy))
            total = total + sc + mag
            valid += 1
        return total / max(valid, 1)


class HybridSignalLoss(nn.Module):
    def __init__(self, time_weight: float = 1.0, stft_weight: float = 0.25):
        super().__init__()
        self.time_weight = time_weight
        self.stft_weight = stft_weight
        self.stft_loss = MultiResSTFTLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l_time = F.l1_loss(pred, target)
        l_stft = self.stft_loss(pred, target)
        return self.time_weight * l_time + self.stft_weight * l_stft
