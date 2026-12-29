"""Unified multi-hardware Wi-Fi CSI dataset combining:
  - UT-HAR (Intel 5300: 90 x 250)
  - NTU-Fi_HAR (Atheros: 342 x 500)
  - NTU-Fi-HumanID (Atheros: 342 x 500)
  - Widar 3.0 BVP (CSV: 22 x 400 velocity profile -> transposed to 400 x 22)
  - Synthetic through-wall Wi-Fi CSI (30 x 256, optional mix)

All matrices are resampled to a unified (target_channels, target_time) shape
(default: 90 x 256, power-of-2 time length for clean U-Net pooling), with
per-subcarrier static DC offset removed BEFORE normalization.
"""

from pathlib import Path
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.datasets.synthetic_csi import simulate_csi_pair


def _resize_csi(arr: np.ndarray, target_c: int, target_t: int) -> np.ndarray:
    """Bilinearly resize a 2D CSI matrix (C, T) -> (target_c, target_t)."""
    if arr.shape == (target_c, target_t):
        return arr.astype(np.float32)
    t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    out = F.interpolate(t, size=(target_c, target_t), mode="bilinear", align_corners=False)
    return out.squeeze(0).squeeze(0).numpy().astype(np.float32)


def _normalize_csi(arr: np.ndarray) -> np.ndarray:
    """Subtract per-subcarrier static DC offset, then scale to unit std."""
    centered = arr - arr.mean(axis=-1, keepdims=True)
    return (centered / (float(centered.std()) + 1e-8)).astype(np.float32)


def _add_through_wall_noise(
    rng: np.random.Generator,
    clean: np.ndarray,
    fs: float = 100.0,
    hard_aug: bool = False,
) -> np.ndarray:
    c, t = clean.shape
    noisy = clean.copy()
    snr_lo = -8.0 if hard_aug else -5.0
    snr_db = float(rng.uniform(snr_lo, 12.0))
    sig_pow = float(np.mean(clean**2)) + 1e-12
    noise_std = np.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
    noisy += rng.normal(0.0, noise_std, size=(c, t)).astype(np.float32)

    spike_prob = 0.65 if hard_aug else 0.6
    if rng.random() < spike_prob:
        n_spikes = int(rng.integers(1, 14 if hard_aug else 8))
        ti = rng.integers(0, t, size=n_spikes)
        hi_mag = 6.0 if hard_aug else 5.0
        noisy[:, ti] += rng.choice([-1.0, 1.0], size=n_spikes) * rng.uniform(2.5, hi_mag, size=n_spikes)

    if rng.random() < 0.5:
        tt = np.linspace(0.0, 1.0, t, dtype=np.float32)
        drift = rng.uniform(0.2, 0.8) * np.sin(2 * np.pi * rng.uniform(0.3, 1.2) * tt + rng.uniform(0, 2 * np.pi))
        noisy += drift[None, :]

    if hard_aug:
        # Stacked multi-corruption ("hell mode" exposure) 25% of the time
        hell_stack = rng.random() < 0.25

        # 1. In-band periodic clutter (fan/AC harmonics inside human motion band)
        if hell_stack or rng.random() < 0.45:
            tt_s = np.arange(t, dtype=np.float32) / fs
            f0 = float(rng.uniform(1.0, 1.8))
            phase = float(rng.uniform(0.0, 2 * np.pi))
            spatial = np.cos(np.linspace(0.0, 3.0 * np.pi, c, dtype=np.float32) + float(rng.uniform(0.0, np.pi)))
            env = 0.75 + 0.25 * np.sin(2 * np.pi * 0.35 * tt_s)
            wave = env * (np.sin(2 * np.pi * f0 * tt_s + phase) + 0.45 * np.sin(2 * np.pi * (2 * f0) * tt_s + 0.7))
            noisy += float(rng.uniform(0.35, 0.95)) * np.outer(spatial, wave)

        # 2. Mid-window AGC gain step jump
        if hell_stack or rng.random() < 0.40:
            cut = int(rng.integers(t // 3, (2 * t) // 3))
            noisy[:, cut:] *= float(rng.uniform(1.4, 2.2))
            noisy[:, cut:] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.25, 0.65))

        # 3. Packet dropout bursts (5% to 45% missing columns)
        if hell_stack or rng.random() < 0.50:
            target_drops = int(t * float(rng.uniform(0.05, 0.45)))
            dropped = 0
            while dropped < target_drops:
                if rng.random() < 0.6:
                    w = int(rng.integers(4, 15))
                    s = int(rng.integers(0, max(1, t - w)))
                    noisy[:, s:s + w] = 0.0
                    dropped += w
                else:
                    noisy[:, int(rng.integers(0, t))] = 0.0
                    dropped += 1

        # 4. Dead subcarrier bands (10% to 35% frequency-selective fading)
        if hell_stack or rng.random() < 0.25:
            target_dead = max(1, int(c * float(rng.uniform(0.10, 0.35))))
            dead = 0
            while dead < target_dead:
                band = int(rng.integers(3, 10))
                start = int(rng.integers(0, max(1, c - band)))
                noisy[start:start + band, :] = 0.0
                dead += band

        # 5. Sweeping BLE / FM chirp jammer
        if hell_stack or rng.random() < 0.25:
            tt_s = np.arange(t, dtype=np.float32) / fs
            f0 = float(rng.uniform(0.5, 2.0))
            f1 = float(rng.uniform(15.0, 40.0))
            dur = max(float(tt_s[-1]), 1e-6)
            phase = 2.0 * np.pi * (f0 * tt_s + 0.5 * (f1 - f0) * (tt_s ** 2) / dur) + float(rng.uniform(0.0, 2 * np.pi))
            spatial = np.cos(np.linspace(0.0, 4.0 * np.pi, c, dtype=np.float32) + float(rng.uniform(0.0, np.pi)))
            noisy += float(rng.uniform(0.35, 0.95)) * np.outer(spatial, np.sin(phase))

        # 6. Non-linear ADC saturation clipping (after gain steps & spikes)
        if hell_stack or rng.random() < 0.25:
            gain = float(rng.uniform(1.6, 2.8))
            limit = float(rng.uniform(0.9, 1.8))
            noisy = np.clip(noisy * gain, -limit, limit).astype(np.float32)

    return (noisy - noisy.mean(axis=-1, keepdims=True)).astype(np.float32)


class UnifiedCSIDataset(Dataset):
    """Merged cross-hardware Wi-Fi CSI dataset."""

    def __init__(
        self,
        ut_har_path: str | Path | None = None,
        ntu_dirs: list[str | Path] | None = None,
        widar_dirs: list[str | Path] | None = None,
        widar_max_samples: int = 0,
        synthetic_count: int = 2000,
        target_channels: int = 90,
        target_time: int = 256,
        fs: float = 100.0,
        seed: int = 42,
        dynamic_noise: bool = False,
        hard_aug: bool = False,
    ):
        self.target_c = target_channels
        self.target_t = target_time
        self.fs = fs
        self.seed = seed
        self.dynamic_noise = dynamic_noise
        self.hard_aug = hard_aug

        self.entries: list[tuple[str, object]] = []
        self.ut_har_data: np.ndarray | None = None

        counts = {"ut_har": 0, "ntu_fi": 0, "widar": 0, "synthetic": 0}

        if ut_har_path is not None and Path(ut_har_path).exists():
            raw = np.load(Path(ut_har_path)).astype(np.float32)
            if raw.ndim == 2:
                raw = raw.reshape(len(raw), 250, 90)
            if raw.ndim == 4:
                raw = raw.squeeze(1)
            if raw.shape[1] == 250 and raw.shape[2] == 90:
                raw = np.transpose(raw, (0, 2, 1))
            self.ut_har_data = raw
            for i in range(len(raw)):
                self.entries.append(("ut_har", i))
            counts["ut_har"] = len(raw)

        if ntu_dirs:
            for d in ntu_dirs:
                p = Path(d)
                if p.exists():
                    for f in sorted(p.rglob("*.mat")):
                        self.entries.append(("ntu_fi", f))
                        counts["ntu_fi"] += 1

        if widar_dirs:
            widar_files: list[Path] = []
            for d in widar_dirs:
                p = Path(d)
                if p.exists():
                    widar_files.extend(sorted(p.rglob("*.csv")))
            if widar_max_samples > 0 and len(widar_files) > widar_max_samples:
                rng_w = np.random.default_rng(self.seed)
                chosen = rng_w.choice(len(widar_files), size=widar_max_samples, replace=False)
                widar_files = [widar_files[i] for i in sorted(chosen)]
            for f in widar_files:
                self.entries.append(("widar", f))
                counts["widar"] += 1

        for i in range(synthetic_count):
            self.entries.append(("synthetic", i))
            counts["synthetic"] += 1

        if not self.entries:
            raise ValueError("No CSI data sources found for UnifiedCSIDataset.")

        print(
            f"UnifiedCSIDataset ready -> total={len(self.entries):,} "
            f"(UT-HAR={counts['ut_har']:,}, NTU-Fi={counts['ntu_fi']:,}, Widar={counts['widar']:,}, Synthetic={counts['synthetic']:,}) "
            f"| shape=({self.target_c}, {self.target_t})",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng() if self.dynamic_noise else np.random.default_rng(self.seed + idx)
        src, payload = self.entries[idx]

        if src == "ut_har":
            arr = self.ut_har_data[int(payload)]  # type: ignore[index]
            clean = _normalize_csi(_resize_csi(arr, self.target_c, self.target_t))
        elif src == "ntu_fi":
            arr = sio.loadmat(str(payload))["CSIamp"].astype(np.float32)
            if arr.ndim == 3:
                arr = arr.reshape(-1, arr.shape[-1])
            # Subsample 2000 -> 500 first for speed before resizing to target_t
            if arr.shape[-1] > 1000:
                arr = arr[:, ::4]
            clean = _normalize_csi(_resize_csi(arr, self.target_c, self.target_t))
        elif src == "widar":
            try:
                raw_w = np.loadtxt(str(payload), delimiter=",", dtype=np.float32)
            except ValueError:
                raw_w = np.genfromtxt(str(payload), delimiter=",", dtype=np.float32)
                raw_w = np.nan_to_num(raw_w, nan=0.0)
            # SenseFi Widar BVP is (22, 20, 20) -> (400 velocity bins, 22 time steps)
            if raw_w.ndim == 1 and raw_w.size == 22 * 400:
                arr = raw_w.reshape(22, 400).T
            elif raw_w.ndim == 2:
                arr = raw_w.reshape(raw_w.shape[0], -1).T if raw_w.shape[0] < raw_w.shape[1] else raw_w
            else:
                arr = raw_w.reshape(22, -1).T
            clean = _normalize_csi(_resize_csi(arr, self.target_c, self.target_t))
        else:
            _, clean_sim = simulate_csi_pair(rng, num_subcarriers=30, time_len=self.target_t, fs=self.fs)
            clean = _normalize_csi(_resize_csi(clean_sim, self.target_c, self.target_t))

        # 12% clean identity pass-through so the model learns pred_noise ≈ 0 on spotless CSI
        if self.hard_aug and rng.random() < 0.12:
            return torch.from_numpy(clean.copy()), torch.from_numpy(clean)

        noisy = _add_through_wall_noise(rng, clean, fs=self.fs, hard_aug=self.hard_aug)

        if self.hard_aug and rng.random() < 0.30:
            # Mix in a 2nd person (and 50% of the time a 3rd person -> 15% crowd overlap)
            def _sample_person() -> np.ndarray:
                if self.ut_har_data is not None and len(self.ut_har_data) > 1:
                    o_idx = int(rng.integers(0, len(self.ut_har_data)))
                    return _normalize_csi(_resize_csi(self.ut_har_data[o_idx], self.target_c, self.target_t))
                _, o_sim = simulate_csi_pair(rng, num_subcarriers=30, time_len=self.target_t, fs=self.fs)
                return _normalize_csi(_resize_csi(o_sim, self.target_c, self.target_t))

            noisy = noisy + float(rng.uniform(0.30, 0.70)) * _sample_person()
            if rng.random() < 0.50:
                noisy = noisy + float(rng.uniform(0.25, 0.55)) * _sample_person()
            noisy = (noisy - noisy.mean(axis=-1, keepdims=True)).astype(np.float32)

        return torch.from_numpy(noisy), torch.from_numpy(clean)
