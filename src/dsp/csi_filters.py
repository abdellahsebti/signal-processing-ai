"""Classical DSP sanitization filters for multi-channel Wi-Fi CSI signals.

Expected shape: (C, T) where C = subcarriers * antenna_pairs, T = packets / time.
"""

import numpy as np
from scipy.signal import butter, filtfilt


def hampel_filter_csi(csi: np.ndarray, window: int = 7, n_sigmas: float = 3.0) -> np.ndarray:
    """Vectorized-per-channel Hampel filter to remove bursty AGC/interference spikes."""
    out = csi.copy().astype(np.float32)
    c, t = out.shape
    half = window // 2
    k = 1.4826

    for ch in range(c):
        row = out[ch]
        for i in range(t):
            lo = max(0, i - half)
            hi = min(t, i + half + 1)
            seg = row[lo:hi]
            med = np.median(seg)
            mad = k * np.median(np.abs(seg - med)) + 1e-8
            if abs(row[i] - med) > n_sigmas * mad:
                out[ch, i] = med
    return out


def sanitize_phase(phase: np.ndarray) -> np.ndarray:
    """Unwrap phase along subcarriers and remove linear CFO/SFO slope + mean offset.

    Args:
        phase: shape (num_subcarriers, T) in radians.
    """
    unwrapped = np.unwrap(phase, axis=0)
    k, t = unwrapped.shape
    idx = np.arange(k, dtype=np.float32)
    idx_span = max(idx[-1] - idx[0], 1.0)
    slope = (unwrapped[-1, :] - unwrapped[0, :]) / idx_span
    offset = np.mean(unwrapped, axis=0)
    calibrated = unwrapped - np.outer(idx, slope) - offset[None, :]
    return calibrated.astype(np.float32)


def remove_static_clutter(csi: np.ndarray) -> np.ndarray:
    """Remove strong static wall/furniture reflections via per-subcarrier mean subtraction."""
    return (csi - np.mean(csi, axis=-1, keepdims=True)).astype(np.float32)


def bandpass_csi(
    csi: np.ndarray, fs: float = 100.0, lowcut: float = 0.15, highcut: float = 20.0, order: int = 4
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass across time per subcarrier."""
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-4)
    high = min(highcut / nyq, 0.999)
    b, a = butter(order, [low, high], btype="band")
    if csi.shape[-1] <= 3 * max(len(a), len(b)):
        return csi.astype(np.float32)
    return filtfilt(b, a, csi, axis=-1).astype(np.float32)


def classical_csi_baseline(csi: np.ndarray, fs: float = 100.0) -> np.ndarray:
    """Baseline through-wall CSI sanitization chain: clutter removal -> Hampel -> bandpass."""
    y = remove_static_clutter(csi)
    y = hampel_filter_csi(y, window=7, n_sigmas=3.0)
    y = bandpass_csi(y, fs=fs, lowcut=0.15, highcut=min(20.0, 0.45 * fs), order=4)
    return y.astype(np.float32)
