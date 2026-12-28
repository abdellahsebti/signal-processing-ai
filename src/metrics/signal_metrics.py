"""Signal reconstruction & denoising metrics."""

import numpy as np


def compute_snr(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-12) -> float:
    noise = clean - estimate
    p_sig = np.mean(clean**2) + eps
    p_noise = np.mean(noise**2) + eps
    return float(10.0 * np.log10(p_sig / p_noise))


def compute_metrics(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Compute batch-averaged metrics across arrays of shape (N, T) or (T,)."""
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)

    if clean.ndim == 1:
        clean = clean[None, :]
        noisy = noisy[None, :]
        pred = pred[None, :]

    snr_in_list, snr_out_list, rmse_list, prd_list, corr_list = [], [], [], [], []
    for c, n, p in zip(clean, noisy, pred):
        s_in = compute_snr(c, n)
        s_out = compute_snr(c, p)
        err = c - p
        rmse = float(np.sqrt(np.mean(err**2)))
        prd = float(100.0 * np.sqrt(np.sum(err**2) / (np.sum(c**2) + 1e-12)))
        c_std = np.std(c) + 1e-12
        p_std = np.std(p) + 1e-12
        corr = float(np.mean((c - np.mean(c)) * (p - np.mean(p))) / (c_std * p_std))
        snr_in_list.append(s_in)
        snr_out_list.append(s_out)
        rmse_list.append(rmse)
        prd_list.append(prd)
        corr_list.append(corr)

    snr_in = float(np.mean(snr_in_list))
    snr_out = float(np.mean(snr_out_list))
    return {
        "snr_in_db": snr_in,
        "snr_out_db": snr_out,
        "delta_snr_db": snr_out - snr_in,
        "rmse": float(np.mean(rmse_list)),
        "prd_pct": float(np.mean(prd_list)),
        "corr": float(np.mean(corr_list)),
    }
