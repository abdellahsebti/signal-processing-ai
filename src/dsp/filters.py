"""Classical DSP baseline filters for 1D signals & multi-channel CSI."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, savgol_filter


def hampel_filter(x: np.ndarray, window: int = 7, n_sigmas: float = 3.0) -> np.ndarray:
    """Replace impulsive outlier spikes using median & MAD."""
    out = x.copy()
    half = window // 2
    n = len(x)
    k = 1.4826  # Gaussian consistency factor
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = x[lo:hi]
        med = np.median(seg)
        mad = k * np.median(np.abs(seg - med)) + 1e-8
        if abs(x[i] - med) > n_sigmas * mad:
            out[i] = med
    return out


def butter_bandpass(
    x: np.ndarray, fs: float, lowcut: float = 0.8, highcut: float = 90.0, order: int = 4
) -> np.ndarray:
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-4)
    high = min(highcut / nyq, 0.999)
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, x).astype(np.float32)


def notch_filter(x: np.ndarray, fs: float, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    if freq >= 0.48 * fs:
        return x.astype(np.float32)
    b, a = iirnotch(freq, q, fs)
    return filtfilt(b, a, x).astype(np.float32)


def savgol_smooth(x: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
    wl = min(window_length, len(x) if len(x) % 2 == 1 else len(x) - 1)
    if wl <= polyorder:
        return x.astype(np.float32)
    return savgol_filter(x, window_length=wl, polyorder=polyorder).astype(np.float32)


def classical_baseline(x: np.ndarray, fs: float = 500.0) -> np.ndarray:
    """Apply baseline DSP chain: bandpass -> 50 Hz & 60 Hz notch -> Savitzky-Golay."""
    y = butter_bandpass(x, fs=fs, lowcut=0.8, highcut=min(120.0, 0.45 * fs), order=4)
    y = notch_filter(y, fs=fs, freq=50.0, q=30.0)
    y = notch_filter(y, fs=fs, freq=60.0, q=30.0)
    y = savgol_smooth(y, window_length=11, polyorder=3)
    return y.astype(np.float32)
