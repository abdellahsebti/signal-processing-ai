"""On-the-fly multi-subcarrier Wi-Fi CSI simulator & real UT-HAR loader.

Generates paired (noisy_csi, clean_human_csi) tensors of shape (C, T) where:
  - C = number of OFDM subcarriers (e.g., 30 for Intel 5300, 90 for UT-HAR)
  - T = time packets (e.g., 256)
"""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def simulate_csi_pair(
    rng: np.random.Generator,
    num_subcarriers: int = 30,
    time_len: int = 256,
    fs: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a through-wall Wi-Fi CSI amplitude matrix:
      clean = subtle dynamic human reflection (breathing + walking/gesture Doppler)
      noisy = clean + static wall multipath + slow drift + burst AGC spikes + thermal noise
    """
    t = np.arange(time_len, dtype=np.float32) / fs
    sub_idx = np.linspace(0.0, 1.0, num_subcarriers, dtype=np.float32)[:, None]

    # 1. Dynamic human reflection (spatially coherent across subcarriers)
    clean = np.zeros((num_subcarriers, time_len), dtype=np.float32)
    mode = rng.choice(["breathing", "walking", "gesture", "mixed"])

    if mode in ("breathing", "mixed"):
        f_breath = rng.uniform(0.15, 0.45)  # 9–27 breaths/min
        phase_shift = rng.uniform(0, 2 * np.pi)
        sub_phase = rng.uniform(0.5, 3.0) * sub_idx
        amp = rng.uniform(0.5, 1.0) * (0.6 + 0.4 * np.cos(2 * np.pi * sub_idx * rng.uniform(0.5, 2.0)))
        clean += amp * np.sin(2 * np.pi * f_breath * t[None, :] + phase_shift + sub_phase)

    if mode in ("walking", "mixed"):
        f_doppler = rng.uniform(1.5, 12.0)
        envelope_c = rng.uniform(0.2, 0.8) * (time_len / fs)
        envelope_w = rng.uniform(0.25, 0.7)
        env = np.exp(-0.5 * ((t - envelope_c) / envelope_w) ** 2)[None, :]
        sub_phase = rng.uniform(1.0, 6.0) * sub_idx
        amp = rng.uniform(0.6, 1.3) * (0.5 + 0.5 * np.sin(np.pi * sub_idx + rng.uniform(0, np.pi)))
        clean += amp * env * np.sin(2 * np.pi * f_doppler * t[None, :] + sub_phase)

    if mode == "gesture":
        n_bursts = rng.integers(1, 3)
        for _ in range(n_bursts):
            f0 = rng.uniform(1.0, 5.0)
            f1 = rng.uniform(6.0, 18.0)
            c = rng.uniform(0.2, 0.8) * (time_len / fs)
            w = rng.uniform(0.15, 0.4)
            env = np.exp(-0.5 * ((t - c) / w) ** 2)[None, :]
            chirp = np.sin(2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / (time_len / fs) * t**2))[None, :]
            clean += rng.uniform(0.7, 1.3) * env * chirp * (0.6 + 0.4 * np.cos(2 * np.pi * sub_idx))

    # Normalize clean human component to unit std
    clean = (clean - clean.mean()) / (clean.std() + 1e-8)

    # 2. Through-wall corruptions
    noisy = clean.copy()

    # Strong static wall/furniture multipath clutter (per-subcarrier DC offset)
    static_wall = rng.normal(0.0, rng.uniform(1.5, 4.0), size=(num_subcarriers, 1)).astype(np.float32)
    noisy += static_wall

    # Slow RF/thermal drift across packets
    if rng.random() < 0.7:
        f_drift = rng.uniform(0.02, 0.12)
        drift = rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f_drift * t[None, :] + rng.uniform(0, 2 * np.pi))
        noisy += drift * (0.7 + 0.3 * rng.normal(size=(num_subcarriers, 1)).astype(np.float32))

    # Bursty AGC / interference spikes
    if rng.random() < 0.65:
        n_spikes = rng.integers(1, 8)
        t_idx = rng.integers(0, time_len, size=n_spikes)
        spike_amp = rng.choice([-1.0, 1.0], size=n_spikes) * rng.uniform(2.5, 6.0, size=n_spikes)
        for ti, sa in zip(t_idx, spike_amp):
            noisy[:, ti] += sa * rng.uniform(0.6, 1.2, size=num_subcarriers).astype(np.float32)

    # Broadband wall-attenuation thermal noise scaled to target SNR (-10 to +15 dB)
    snr_db = float(rng.uniform(-10.0, 15.0))
    sig_pow = float(np.mean(clean**2)) + 1e-12
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    thermal = rng.normal(0.0, np.sqrt(noise_pow), size=(num_subcarriers, time_len)).astype(np.float32)
    noisy += thermal

    # Subtract per-window mean so inputs stay numerically centered for NN
    noisy = noisy - np.mean(noisy, axis=-1, keepdims=True)
    return noisy.astype(np.float32), clean.astype(np.float32)


class SyntheticCSIDataset(Dataset):
    """Infinite-style on-the-fly Wi-Fi CSI dataset (0 GB disk, minimal RAM)."""

    def __init__(
        self,
        num_samples: int = 20000,
        num_subcarriers: int = 30,
        time_len: int = 256,
        fs: float = 100.0,
        seed: int = 42,
    ):
        self.num_samples = num_samples
        self.num_subcarriers = num_subcarriers
        self.time_len = time_len
        self.fs = fs
        self.base_seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + idx)
        noisy, clean = simulate_csi_pair(rng, self.num_subcarriers, self.time_len, self.fs)
        return torch.from_numpy(noisy), torch.from_numpy(clean)


class RealUTHarDenoisingDataset(Dataset):
    """Loads SenseFi UT-HAR Wi-Fi CSI (N, 1, 250, 90) -> (90, 250) and adds through-wall noise."""

    def __init__(self, npy_path: Path, seed: int = 42, dynamic_noise: bool = False):
        raw = np.load(npy_path).astype(np.float32)
        # UT-HAR shape is typically (N, 250, 90) or (N, 22500) -> transpose to (N, 90, 250)
        if raw.ndim == 2:
            raw = raw.reshape(len(raw), 250, 90)
        if raw.ndim == 4:
            raw = raw.squeeze(1)
        if raw.shape[1] == 250 and raw.shape[2] == 90:
            raw = np.transpose(raw, (0, 2, 1))
        # Remove per-subcarrier static DC offset BEFORE normalizing so input & target match
        raw = raw - raw.mean(axis=-1, keepdims=True)
        std = raw.std(axis=(1, 2), keepdims=True) + 1e-8
        self.clean = (raw / std).astype(np.float32)
        self.seed = seed
        self.dynamic_noise = dynamic_noise

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng() if self.dynamic_noise else np.random.default_rng(self.seed + idx)
        clean = self.clean[idx]
        c, t = clean.shape
        noisy = clean.copy()

        # Add realistic extra through-wall thermal noise + AGC spikes
        snr_db = float(rng.uniform(-5.0, 12.0))
        sig_pow = float(np.mean(clean**2)) + 1e-12
        noise_std = np.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
        noisy += rng.normal(0.0, noise_std, size=(c, t)).astype(np.float32)
        if rng.random() < 0.6:
            n_spikes = rng.integers(1, 6)
            ti = rng.integers(0, t, size=n_spikes)
            noisy[:, ti] += rng.choice([-1.0, 1.0], size=n_spikes) * rng.uniform(2.5, 5.0, size=n_spikes)
        noisy = noisy - np.mean(noisy, axis=-1, keepdims=True)
        return torch.from_numpy(noisy.astype(np.float32)), torch.from_numpy(clean)
