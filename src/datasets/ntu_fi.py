"""Real NTU-Fi Wi-Fi CSI (.mat) denoising dataset loader (NTU-Fi_HAR + NTU-Fi-HumanID).

Reads Atheros CSI files containing key 'CSIamp' shaped (342, 2000) -> subsampled (::4)
to (342, 500) where 342 = 3 antenna pairs x 114 OFDM subcarriers.
"""

from pathlib import Path
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


class RealNTUFiDenoisingDataset(Dataset):
    """Loads .mat CSI files from one or more directories and applies through-wall noise."""

    def __init__(
        self,
        root_dirs: list[str | Path],
        modal: str = "CSIamp",
        subsample: int = 4,
        seed: int = 42,
        dynamic_noise: bool = False,
    ):
        self.files: list[Path] = []
        for d in root_dirs:
            p = Path(d)
            if p.exists():
                self.files.extend(sorted(p.rglob("*.mat")))
        if not self.files:
            raise FileNotFoundError(f"No .mat files found in: {root_dirs}")

        self.modal = modal
        self.subsample = subsample
        self.seed = seed
        self.dynamic_noise = dynamic_noise

    def __len__(self) -> int:
        return len(self.files)

    def _load_clean(self, path: Path) -> np.ndarray:
        x = sio.loadmat(str(path))[self.modal].astype(np.float32)
        if self.subsample > 1:
            x = x[:, :: self.subsample]
        # Ensure shape is (C, T) = (342, 500)
        if x.ndim == 3:
            x = x.reshape(-1, x.shape[-1])
        # Remove per-subcarrier static DC offset BEFORE normalizing
        x = x - x.mean(axis=-1, keepdims=True)
        std = float(x.std()) + 1e-8
        return (x / std).astype(np.float32)

    def __getitem__(self, idx: int):
        clean = self._load_clean(self.files[idx])
        c, t = clean.shape
        rng = np.random.default_rng() if self.dynamic_noise else np.random.default_rng(self.seed + idx)

        noisy = clean.copy()
        snr_db = float(rng.uniform(-5.0, 12.0))
        sig_pow = float(np.mean(clean**2)) + 1e-12
        noise_std = np.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
        noisy += rng.normal(0.0, noise_std, size=(c, t)).astype(np.float32)

        if rng.random() < 0.6:
            n_spikes = rng.integers(1, 8)
            ti = rng.integers(0, t, size=n_spikes)
            noisy[:, ti] += rng.choice([-1.0, 1.0], size=n_spikes) * rng.uniform(2.5, 5.0, size=n_spikes)

        noisy = noisy - np.mean(noisy, axis=-1, keepdims=True)
        return torch.from_numpy(noisy.astype(np.float32)), torch.from_numpy(clean)
