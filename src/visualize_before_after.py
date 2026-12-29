"""Generate a before/after comparison image for the trained Wi-Fi CSI filter.

Saves a high-resolution PNG showing:
  - Row 1: Heatmaps (90 subcarriers x 256 packets) for Noisy (Before), Filtered (After),
           Clean Ground Truth, and Removed Noise (Before - After)
  - Row 2: Single-subcarrier waveform & FFT magnitude spectrum comparison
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


def main():
    parser = argparse.ArgumentParser(description="Save before/after Wi-Fi CSI filtering picture.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/csi_unified_csi_best.pt")
    parser.add_argument("--arch", choices=["resunet1d", "resunet1d_pro", "resunet2d"], default="resunet1d_pro")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--ut-har-test", type=str, default="data/raw/csi/UT_HAR/data/X_test.csv")
    parser.add_argument("--sample-idx", type=int, default=0, help="Index inside the test dataset.")
    parser.add_argument("--subcarrier", type=int, default=45, help="Subcarrier index for waveform & FFT plots.")
    parser.add_argument("--target-channels", type=int, default=90)
    parser.add_argument("--time-len", type=int, default=256)
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--out", type=str, default="results/plots/before_after_csi.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    # Load unseen UT-HAR test set (no training overlap)
    ds = UnifiedCSIDataset(
        ut_har_path=args.ut_har_test,
        ntu_dirs=None,
        synthetic_count=0,
        target_channels=args.target_channels,
        target_time=args.time_len,
        fs=args.fs,
        seed=args.seed,
        dynamic_noise=False,
    )
    idx = max(0, min(args.sample_idx, len(ds) - 1))
    noisy_t, clean_t = ds[idx]

    if args.arch == "resunet1d_pro":
        model = ResUNet1DPro(in_channels=args.target_channels, base_channels=args.base_channels).to(device)
    elif args.arch == "resunet2d":
        model = ResUNet2D(in_channels=args.target_channels, base_channels=args.base_channels).to(device)
    else:
        model = ResUNet1D(in_channels=args.target_channels, base_channels=args.base_channels).to(device)

    ckpt_path = Path(args.checkpoint)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        pred_t = model(noisy_t.unsqueeze(0).to(device)).squeeze(0).cpu()

    noisy = noisy_t.numpy()
    clean = clean_t.numpy()
    pred = pred_t.numpy()
    removed = noisy - pred

    m_raw = compute_metrics(clean.reshape(1, -1), noisy.reshape(1, -1), noisy.reshape(1, -1))
    m_dl = compute_metrics(clean.reshape(1, -1), noisy.reshape(1, -1), pred.reshape(1, -1))

    # Shared color scale for fair visual comparison across heatmaps
    vmax = float(np.percentile(np.abs(clean), 99))
    vmin = -vmax

    fig = plt.figure(figsize=(16, 8.5), facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.25)

    # Row 1: Heatmaps
    panels = [
        (noisy, f"BEFORE — Noisy CSI Input\nSNR: {m_raw['snr_out_db']:+.2f} dB | RMSE: {m_raw['rmse']:.3f}"),
        (pred, f"AFTER — ResUNet1DPro Filtered\nSNR: {m_dl['snr_out_db']:+.2f} dB ({m_dl['delta_snr_db']:+.2f} dB) | Corr: {m_dl['corr']:.3f}"),
        (clean, "Clean Ground Truth\n(Unseen UT-HAR Test Sample)"),
        (removed, "Removed Noise & Spikes\n(Before − After)"),
    ]
    for col, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(img, aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time (packets)")
        ax.set_ylabel("Subcarrier" if col == 0 else "")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Row 2 Left: Single subcarrier time-domain waveform
    sc = max(0, min(args.subcarrier, args.target_channels - 1))
    t = np.arange(args.time_len) / args.fs
    ax_w = fig.add_subplot(gs[1, :2])
    ax_w.plot(t, noisy[sc], color="#94a3b8", alpha=0.65, linewidth=0.9, label="Before (Noisy)")
    ax_w.plot(t, clean[sc], color="#0f172a", linewidth=1.6, label="Clean Ground Truth")
    ax_w.plot(t, pred[sc], color="#2563eb", linewidth=1.35, alpha=0.95, label="After (Filtered)")
    ax_w.set_title(f"Single Subcarrier Waveform (Channel #{sc})", fontsize=11, fontweight="bold")
    ax_w.set_xlabel("Time (s)")
    ax_w.set_ylabel("Normalized Amplitude")
    ax_w.legend(loc="upper right")
    ax_w.grid(alpha=0.25)

    # Row 2 Right: Frequency spectrum (FFT)
    freqs = np.fft.rfftfreq(args.time_len, d=1.0 / args.fs)
    ax_f = fig.add_subplot(gs[1, 2:])
    ax_f.plot(freqs, np.abs(np.fft.rfft(noisy[sc])), color="#94a3b8", alpha=0.65, linewidth=0.9, label="Before FFT")
    ax_f.plot(freqs, np.abs(np.fft.rfft(clean[sc])), color="#0f172a", linewidth=1.6, label="Clean FFT")
    ax_f.plot(freqs, np.abs(np.fft.rfft(pred[sc])), color="#2563eb", linewidth=1.35, alpha=0.95, label="After FFT")
    ax_f.set_title(f"Frequency Spectrum (FFT — Channel #{sc})", fontsize=11, fontweight="bold")
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("Magnitude")
    ax_f.legend(loc="upper right")
    ax_f.grid(alpha=0.25)

    fig.suptitle(
        f"Through-Wall Wi-Fi CSI Filtering — Sample #{idx}  |  ΔSNR: {m_dl['delta_snr_db']:+.2f} dB  |  RMSE: {m_raw['rmse']:.3f} → {m_dl['rmse']:.3f}  |  Corr: {m_raw['corr']:.3f} → {m_dl['corr']:.3f}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Sample #{idx} | Raw SNR={m_raw['snr_out_db']:+.2f} dB -> Filtered SNR={m_dl['snr_out_db']:+.2f} dB (dSNR={m_dl['delta_snr_db']:+.2f} dB)")
    print(f"RMSE: {m_raw['rmse']:.4f} -> {m_dl['rmse']:.4f} | Corr: {m_raw['corr']:.4f} -> {m_dl['corr']:.4f}")
    print(f"Saved before/after picture -> {out_path}")


if __name__ == "__main__":
    main()
