"""Continuous-stream Wi-Fi CSI denoising with overlapping Hann-window blending.

Eliminates boundary artifacts at t=0 and t=window-1 on long recordings or live
ESP32 / Nexmon packet streams by sliding a 256-packet window with 50% overlap.

Usage example:
    from src.infer_stream import denoise_long_csi
    clean_full = denoise_long_csi(model, csi_matrix, window=256, overlap=0.5, device=device)
"""

import numpy as np
import torch


def denoise_long_csi(
    model: torch.nn.Module,
    csi: np.ndarray,
    window: int = 256,
    overlap: float = 0.5,
    device: torch.device | str = "cpu",
    batch_size: int = 16,
) -> np.ndarray:
    """Denoise a long CSI matrix (C, T_total) with overlapping Hann-windowed inference.

    Args:
        model: Trained PyTorch CSI denoiser expecting (B, C, window).
        csi: Input array of shape (C, T_total), float32/float64.
        window: Model window length (default 256 packets).
        overlap: Fractional overlap between adjacent windows in [0.0, 0.9) (default 0.5).
        device: Torch device for inference.
        batch_size: Number of sliding windows processed per forward pass.

    Returns:
        Denoised array of shape (C, T_total) in float32.
    """
    arr = np.asarray(csi, dtype=np.float32)
    c, total_t = arr.shape
    if total_t <= window:
        pad = window - total_t
        padded = np.pad(arr, ((0, 0), (0, pad)), mode="edge") if pad > 0 else arr
        x = torch.from_numpy(padded).unsqueeze(0).to(device)
        with torch.no_grad():
            y = model(x).squeeze(0).cpu().numpy()
        return y[:, :total_t].astype(np.float32)

    stride = max(1, int(round(window * (1.0 - overlap))))
    starts = list(range(0, total_t - window + 1, stride))
    if starts[-1] != total_t - window:
        starts.append(total_t - window)

    # Periodic-safe Hann taper with small floor so outer edge samples remain normalized
    hann = np.hanning(window).astype(np.float32)
    hann = np.maximum(hann, 1e-3)

    acc = np.zeros((c, total_t), dtype=np.float32)
    weights = np.zeros((1, total_t), dtype=np.float32)

    model.eval()
    for i in range(0, len(starts), batch_size):
        chunk_starts = starts[i : i + batch_size]
        batch = np.stack([arr[:, s : s + window] for s in chunk_starts], axis=0)
        bx = torch.from_numpy(batch).to(device)
        with torch.no_grad():
            preds = model(bx).cpu().numpy()
        for s, p in zip(chunk_starts, preds):
            acc[:, s : s + window] += p * hann[None, :]
            weights[:, s : s + window] += hann[None, :]

    return (acc / np.maximum(weights, 1e-8)).astype(np.float32)
