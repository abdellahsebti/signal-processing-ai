"""True 2D / 3D visualization for Wi-Fi CSI denoising models (ResUNet2D / 1D).

Saves a high-resolution PNG showing:
  - Row 1: 2D CSI Amplitude Heatmaps (90 subcarriers x 256 packets)
           Before (Noisy) | After (Filtered) | Clean Ground Truth | Removed (Before - After)
  - Row 2: 2D Joint Frequency-Doppler FFT Spectra (log1p(|fftshift(fft2)|))
           Before 2D FFT  | After 2D FFT     | Clean 2D FFT       | Residual Error |After - Clean|
  - Row 3: 3D Surface Plots (Subcarrier x Time x Amplitude)
           Before (Noisy) | After (Filtered) | Clean Ground Truth
"""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.datasets.unified_csi import UnifiedCSIDataset
from src.metrics.signal_metrics import compute_metrics
from src.models.unet1d import ResUNet1D
from src.models.unet1d_pro import ResUNet1DPro
from src.models.unet2d import ResUNet2D


def _fft2_log_mag(mat: np.ndarray) -> np.ndarray:
    """Compute centered 2D FFT log-magnitude spectrum of a (C, T) matrix."""
    spec = np.fft.fftshift(np.fft.fft2(mat))
    return np.log1p(np.abs(spec))


def _load_model(arch: str, in_channels: int, base_channels: int, device: torch.device) -> torch.nn.Module:
    if arch == "resunet2d":
        return ResUNet2D(in_channels=in_channels, base_channels=base_channels).to(device)
    if arch == "resunet1d_pro":
        return ResUNet1DPro(in_channels=in_channels, base_channels=base_channels).to(device)
    return ResUNet1D(in_channels=in_channels, base_channels=base_channels).to(device)


def main():
    parser = argparse.ArgumentParser(description="Save true 2D + 2D-FFT + 3D-surface Wi-Fi CSI visualization.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/csi_unified_2d_best.pt")
    parser.add_argument("--arch", choices=["resunet2d", "resunet1d_pro", "resunet1d"], default="resunet2d")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--ut-har-test", type=str, default="data/raw/csi/UT_HAR/data/X_test.csv")
    parser.add_argument("--sample-idx", type=int, default=0, help="Index inside the unseen UT-HAR test set.")
    parser.add_argument("--target-channels", type=int, default=90)
    parser.add_argument("--time-len", type=int, default=256)
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--out", type=str, default="results/plots/before_after_2d_full.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    # Load unseen UT-HAR test set (no Widar dilution, exact apples-to-apples test)
    ds = UnifiedCSIDataset(
        ut_har_path=args.ut_har_test,
        ntu_dirs=None,
        widar_dirs=None,
        synthetic_count=0,
        target_channels=args.target_channels,
        target_time=args.time_len,
        fs=args.fs,
        seed=args.seed,
        dynamic_noise=False,
    )
    idx = max(0, min(args.sample_idx, len(ds) - 1))
    noisy_t, clean_t = ds[idx]

    model = _load_model(args.arch, args.target_channels, args.base_channels, device)
    ckpt_path = Path(args.checkpoint)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        pred_t = model(noisy_t.unsqueeze(0).to(device)).squeeze(0).cpu()

    noisy = noisy_t.numpy()
    clean = clean_t.numpy()
    pred = pred_t.numpy()
    removed = noisy - pred
    abs_err = np.abs(pred - clean)

    m_raw = compute_metrics(clean.reshape(1, -1), noisy.reshape(1, -1), noisy.reshape(1, -1))
    m_dl = compute_metrics(clean.reshape(1, -1), noisy.reshape(1, -1), pred.reshape(1, -1))

    # Shared scales for fair visual comparison
    vmax = float(np.percentile(np.abs(clean), 99))
    vmin = -vmax

    spec_noisy = _fft2_log_mag(noisy)
    spec_pred = _fft2_log_mag(pred)
    spec_clean = _fft2_log_mag(clean)
    smax = float(np.percentile(spec_clean, 99.5))

    # Frequency axes for 2D FFT
    t_freqs = np.fft.fftshift(np.fft.fftfreq(args.time_len, d=1.0 / args.fs))
    c_freqs = np.fft.fftshift(np.fft.fftfreq(args.target_channels, d=1.0))
    fft_extent = [float(t_freqs[0]), float(t_freqs[-1]), float(c_freqs[0]), float(c_freqs[-1])]

    fig = plt.figure(figsize=(17.5, 13.0), facecolor="white")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 1.25], hspace=0.40, wspace=0.28)

    # --- Row 1: 2D CSI Heatmaps ---
    row1 = [
        (noisy, f"BEFORE — Noisy CSI (2D)\nSNR: {m_raw['snr_out_db']:+.2f} dB | RMSE: {m_raw['rmse']:.3f}"),
        (pred, f"AFTER — {args.arch} Filtered (2D)\nSNR: {m_dl['snr_out_db']:+.2f} dB ({m_dl['delta_snr_db']:+.2f} dB) | Corr: {m_dl['corr']:.3f}"),
        (clean, "Clean Ground Truth (2D)\n(Unseen UT-HAR Test Sample)"),
        (removed, "Removed Noise & Spikes\n(Before − After)"),
    ]
    for col, (img, title) in enumerate(row1):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(img, aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (packets)")
        ax.set_ylabel("Subcarrier" if col == 0 else "")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # --- Row 2: 2D Joint FFT Spectra + Absolute Error Map ---
    row2 = [
        (spec_noisy, "magma", 0.0, smax, fft_extent, "2D FFT — Before (Noisy)\nlog(1 + |FFT2|)"),
        (spec_pred, "magma", 0.0, smax, fft_extent, f"2D FFT — After ({args.arch})\nlog(1 + |FFT2|)"),
        (spec_clean, "magma", 0.0, smax, fft_extent, "2D FFT — Clean Ground Truth\nlog(1 + |FFT2|)"),
        (abs_err, "inferno", 0.0, vmax * 0.75, None, f"Residual Error Map\n|After − Clean| (MAE={float(abs_err.mean()):.3f})"),
    ]
    for col, (img, cmap, lo, hi, extent, title) in enumerate(row2):
        ax = fig.add_subplot(gs[1, col])
        if extent is not None:
            im = ax.imshow(img, aspect="auto", cmap=cmap, vmin=lo, vmax=hi, origin="lower", extent=extent)
            ax.set_xlabel("Doppler / Time Freq (Hz)")
            ax.set_ylabel("Subcarrier Spatial Freq" if col == 0 else "")
        else:
            im = ax.imshow(img, aspect="auto", cmap=cmap, vmin=lo, vmax=hi, origin="lower")
            ax.set_xlabel("Time (packets)")
            ax.set_ylabel("Subcarrier")
        ax.set_title(title, fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # --- Row 3: 3D Surface Plots (Subcarrier x Time x Amplitude) ---
    # Lightly downsample for crisp, fast 3D rendering
    step_c = max(1, args.target_channels // 45)
    step_t = max(1, args.time_len // 64)
    c_grid = np.arange(0, args.target_channels, step_c)
    t_grid = np.arange(0, args.time_len, step_t)
    TT, CC = np.meshgrid(t_grid, c_grid)
    z_lim = max(vmax * 1.4, float(np.percentile(np.abs(noisy), 99.5)))

    surf_panels = [
        (noisy[::step_c, ::step_t], "BEFORE — 3D CSI Surface (Noisy)"),
        (pred[::step_c, ::step_t], f"AFTER — 3D CSI Surface ({args.arch})"),
        (clean[::step_c, ::step_t], "CLEAN — 3D CSI Surface (Ground Truth)"),
    ]
    for i, (Z, title) in enumerate(surf_panels):
        ax3 = fig.add_subplot(gs[2, i], projection="3d")
        surf = ax3.plot_surface(
            TT, CC, np.clip(Z, -z_lim, z_lim),
            cmap="RdBu_r", vmin=vmin, vmax=vmax,
            linewidth=0, antialiased=True, rcount=45, ccount=64,
        )
        ax3.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax3.set_xlabel("Time", fontsize=8)
        ax3.set_ylabel("Subcarrier", fontsize=8)
        ax3.set_zlabel("Amp", fontsize=8)
        ax3.set_zlim(-z_lim, z_lim)
        ax3.view_init(elev=30, azim=-55)
        ax3.tick_params(labelsize=7)

    # Bottom-right panel: concise metric summary card
    ax_info = fig.add_subplot(gs[2, 3])
    ax_info.axis("off")
    summary_text = (
        f"2D Signal Evaluation Summary\n"
        f"────────────────────────────\n"
        f"Model : {args.arch}\n"
        f"Ckpt  : {ckpt_path.name}\n"
        f"Sample: UT-HAR Test #{idx}\n"
        f"Shape : {args.target_channels} × {args.time_len}\n\n"
        f"SNR   : {m_raw['snr_out_db']:+.2f} → {m_dl['snr_out_db']:+.2f} dB\n"
        f"ΔSNR  : {m_dl['delta_snr_db']:+.2f} dB\n"
        f"RMSE  : {m_raw['rmse']:.4f} → {m_dl['rmse']:.4f}\n"
        f"MAE   : {float(np.abs(noisy - clean).mean()):.4f} → {float(abs_err.mean()):.4f}\n"
        f"Corr  : {m_raw['corr']:.4f} → {m_dl['corr']:.4f}\n"
    )
    ax_info.text(
        0.05, 0.50, summary_text,
        va="center", ha="left",
        fontsize=10.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2),
    )

    fig.suptitle(
        f"Real 2D Wi-Fi CSI Filtering ({args.arch}) — Sample #{idx}  |  ΔSNR: {m_dl['delta_snr_db']:+.2f} dB  |  RMSE: {m_raw['rmse']:.3f} → {m_dl['rmse']:.3f}  |  Corr: {m_raw['corr']:.3f} → {m_dl['corr']:.3f}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Sample #{idx} ({args.arch}) | Raw SNR={m_raw['snr_out_db']:+.2f} dB -> Filtered SNR={m_dl['snr_out_db']:+.2f} dB (dSNR={m_dl['delta_snr_db']:+.2f} dB)")
    print(f"RMSE: {m_raw['rmse']:.4f} -> {m_dl['rmse']:.4f} | Corr: {m_raw['corr']:.4f} -> {m_dl['corr']:.4f}")
    print(f"Saved real 2D visualization -> {out_path}")


if __name__ == "__main__":
    main()
