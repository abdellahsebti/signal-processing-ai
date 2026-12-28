"""Create a live-style MP4 animation demonstrating Wi-Fi CSI denoising on real unseen data.

Shows synchronized, packet-by-packet playback (90 subcarriers x 256 packets):
  - Top row: 2D CSI heatmaps sweeping left-to-right (Raw Noisy | AI Filtered | Clean Reference)
  - Middle row: Single subcarrier (#45) waveform unfolding in real time
  - Bottom bar: Live cumulative SNR, dSNR, RMSE, and Correlation counters + concept pipeline

Saves an H.264 (yuv420p) .mp4 compatible with Windows, phones, LinkedIn, and Discord.

Usage (PowerShell):
  .\.venv\Scripts\python.exe -m src.animate_csi --checkpoint checkpoints\csi_unified_2d_best.pt --arch resunet2d
  .\.venv\Scripts\python.exe -m src.animate_csi --checkpoint checkpoints\csi_unified_csi_best.pt --arch resunet1d_pro --out checkpoints\csi_1d_demo.mp4
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import torch

from src.datasets.unified_csi import UnifiedCSIDataset
from src.metrics.signal_metrics import compute_metrics
from src.models.unet1d import ResUNet1D
from src.models.unet1d_pro import ResUNet1DPro
from src.models.unet2d import ResUNet2D


def _build_model(arch: str, in_channels: int, base_channels: int, device: torch.device) -> torch.nn.Module:
    if arch == "resunet2d":
        return ResUNet2D(in_channels=in_channels, base_channels=base_channels).to(device)
    if arch == "resunet1d_pro":
        return ResUNet1DPro(in_channels=in_channels, base_channels=base_channels).to(device)
    return ResUNet1D(in_channels=in_channels, base_channels=base_channels).to(device)


def _first_existing(candidates: list[str]) -> str:
    for c in candidates:
        if Path(c).exists():
            return c
    return candidates[0]


def _configure_ffmpeg(matplotlib_mod) -> bool:
    """Return True if an ffmpeg executable is available for MP4 encoding."""
    if shutil.which("ffmpeg"):
        return True
    try:
        import imageio_ffmpeg  # type: ignore
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            matplotlib_mod.rcParams["animation.ffmpeg_path"] = exe
            return True
    except Exception:
        pass
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a live-sweeping MP4 demo of Wi-Fi CSI denoising.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/csi_unified_2d_best.pt")
    parser.add_argument("--arch", choices=["resunet2d", "resunet1d_pro", "resunet1d"], default="resunet2d")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--ut-har-test", type=str, default="")
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--channel-idx", type=int, default=45, help="Subcarrier index for waveform plot.")
    parser.add_argument("--target-channels", type=int, default=90)
    parser.add_argument("--time-len", type=int, default=256)
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--sweep-seconds", type=float, default=10.0, help="Duration of the packet sweep.")
    parser.add_argument("--hold-seconds", type=float, default=3.0, help="Freeze duration on final frame.")
    parser.add_argument("--out", type=str, default="checkpoints/csi_denoising_demo.mp4")
    parser.add_argument("--show", action="store_true", help="Open interactive preview window after saving.")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.gridspec import GridSpec

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ut_har_path = args.ut_har_test or _first_existing([
        "data/raw/csi/UT_HAR/data/X_test.npy",
        "data/raw/csi/UT_HAR/data/X_test.csv",
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Loading unseen UT-HAR sample #{args.sample_idx}...", flush=True)

    ds = UnifiedCSIDataset(
        ut_har_path=ut_har_path,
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

    model = _build_model(args.arch, args.target_channels, args.base_channels, device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    with torch.no_grad():
        pred_t = model(noisy_t.unsqueeze(0).to(device)).squeeze(0).cpu()

    noisy = noisy_t.numpy()
    clean = clean_t.numpy()
    pred = pred_t.numpy()
    num_ch, num_t = clean.shape
    ch = max(0, min(args.channel_idx, num_ch - 1))
    time_axis = np.arange(num_t, dtype=np.float32) / args.fs

    # Clean technical lab palette (high contrast, zero AI-slop gradients)
    BG = "#FFFFFF"
    INK = "#111111"
    MUTED = "#525252"
    RULE = "#D4D4CE"
    RAW_GRAY = "#8C8C8C"
    ACCENT = "#991B1B"

    # Shared symmetric heatmap scale based on clean signal so bursts clearly stand out
    vmax = float(np.percentile(np.abs(clean), 99.0)) * 1.15
    vmin = -vmax

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    gs = GridSpec(
        3, 3,
        figure=fig,
        height_ratios=[1.18, 0.92, 0.30],
        hspace=0.44,
        wspace=0.14,
        left=0.055,
        right=0.975,
        top=0.84,
        bottom=0.055,
    )

    arch_label = {
        "resunet2d": "ResUNet2D (2D Subcarrier × Time)",
        "resunet1d_pro": "ResUNet1DPro",
        "resunet1d": "ResUNet1D",
    }[args.arch]

    fig.text(0.055, 0.935, "Wi-Fi CSI Through-Wall Signal Denoising", fontsize=17, fontweight="bold", color=INK)
    fig.text(
        0.055, 0.892,
        f"Unseen UT-HAR test sample #{idx}   |   Model: {arch_label}   |   {num_ch} subcarriers × {num_t} packets ({num_t/args.fs:.2f} s)",
        fontsize=10.5, color=MUTED,
    )
    fig.text(0.975, 0.935, "Abdellah Sebti", fontsize=11, fontweight="bold", color=INK, ha="right")

    # Subtle top rule
    fig.add_artist(plt.Line2D([0.055, 0.975], [0.875, 0.875], color=INK, linewidth=1.4, transform=fig.transFigure))

    # Row 1: 2D CSI Heatmaps
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_pred = fig.add_subplot(gs[0, 1])
    ax_clean = fig.add_subplot(gs[0, 2])

    empty = np.full_like(clean, np.nan)
    im_raw = ax_raw.imshow(empty, aspect="auto", origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax,
                           extent=[0, time_axis[-1], 0, num_ch], interpolation="nearest")
    im_pred = ax_pred.imshow(empty, aspect="auto", origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax,
                             extent=[0, time_axis[-1], 0, num_ch], interpolation="nearest")
    im_clean = ax_clean.imshow(empty, aspect="auto", origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax,
                               extent=[0, time_axis[-1], 0, num_ch], interpolation="nearest")

    cursors = []
    titles = [
        (ax_raw, "1. Raw Noisy CSI Input", MUTED),
        (ax_pred, "2. AI Filtered Output", ACCENT),
        (ax_clean, "3. Clean Reference", INK),
    ]
    for ax, title, tcolor in titles:
        ax.set_facecolor("#F4F4F0")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=tcolor, loc="left", pad=8)
        ax.set_xlabel("Time (s)", fontsize=9, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(RULE)
            spine.set_linewidth(0.9)
        ax.axhline(ch, color=INK, linestyle=":", linewidth=0.9, alpha=0.55)
        cur = ax.axvline(0.0, color=INK, linewidth=1.6, alpha=0.9)
        cursors.append(cur)

    ax_raw.set_ylabel("Subcarrier #", fontsize=9.5, color=INK)
    ax_pred.set_yticklabels([])
    ax_clean.set_yticklabels([])

    # Row 2: Live single-subcarrier waveform
    ax_wave = fig.add_subplot(gs[1, :])
    ax_wave.set_facecolor(BG)
    y_pad = max(float(np.percentile(np.abs(noisy[ch]), 99.5)), float(np.max(np.abs(clean[ch]))) * 1.35) * 1.1
    ax_wave.set_xlim(0, time_axis[-1])
    ax_wave.set_ylim(-y_pad, y_pad)
    ax_wave.grid(axis="y", color=RULE, linewidth=0.7, alpha=0.9)
    ax_wave.axhline(0, color=RULE, linewidth=1.0)
    ax_wave.set_title(f"Live Subcarrier #{ch} Waveform — AGC spikes removed while motion wave stays intact",
                      fontsize=11, fontweight="bold", color=INK, loc="left", pad=8)
    ax_wave.set_xlabel("Time (s)", fontsize=9.5, color=MUTED)
    ax_wave.set_ylabel("Normalized Amp.", fontsize=9.5, color=INK)
    ax_wave.tick_params(colors=MUTED, labelsize=8.5)
    for spine in ["top", "right"]:
        ax_wave.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax_wave.spines[spine].set_color(RULE)

    line_raw, = ax_wave.plot([], [], color=RAW_GRAY, linewidth=1.2, alpha=0.85, label="Raw noisy (with spikes & drift)")
    line_clean, = ax_wave.plot([], [], color=INK, linewidth=1.35, linestyle="--", alpha=0.85, label="Clean reference")
    line_pred, = ax_wave.plot([], [], color=ACCENT, linewidth=2.1, label="AI filtered output")
    wave_cursor = ax_wave.axvline(0.0, color=INK, linewidth=1.3, alpha=0.85)
    ax_wave.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=RULE, fontsize=8.8, ncol=3)

    # Row 3: Live metrics readout bar
    ax_meta = fig.add_subplot(gs[2, :])
    ax_meta.set_axis_off()
    ax_meta.add_artist(plt.Line2D([0.0, 1.0], [0.95, 0.95], color=INK, linewidth=1.2, transform=ax_meta.transAxes))

    txt_status = ax_meta.text(0.0, 0.62, "", fontsize=10.5, fontweight="bold", color=INK, transform=ax_meta.transAxes)
    txt_snr = ax_meta.text(0.27, 0.62, "", fontsize=11, fontweight="bold", color=ACCENT, transform=ax_meta.transAxes)
    txt_rmse = ax_meta.text(0.55, 0.62, "", fontsize=10.5, fontweight="bold", color=INK, transform=ax_meta.transAxes)
    txt_corr = ax_meta.text(0.79, 0.62, "", fontsize=10.5, fontweight="bold", color=INK, transform=ax_meta.transAxes)

    txt_pipeline = ax_meta.text(
        0.0, 0.16,
        f"Pipeline:  Noisy Wi-Fi CSI  →  {args.arch}  →  Clean Human Motion Signal     |     Progress updates packet-by-packet",
        fontsize=9.2, color=MUTED, transform=ax_meta.transAxes,
    )

    sweep_frames = max(30, int(round(args.sweep_seconds * args.fps)))
    hold_frames = max(1, int(round(args.hold_seconds * args.fps)))
    total_frames = sweep_frames + hold_frames

    def update(frame_idx: int):
        if frame_idx < sweep_frames:
            frac = (frame_idx + 1) / sweep_frames
            k = max(2, int(round(frac * num_t)))
            is_done = False
        else:
            k = num_t
            is_done = True

        t_now = time_axis[k - 1]

        # Reveal swept columns across the 3 heatmaps
        buf_raw = np.full_like(clean, np.nan)
        buf_pred = np.full_like(clean, np.nan)
        buf_clean = np.full_like(clean, np.nan)
        buf_raw[:, :k] = noisy[:, :k]
        buf_pred[:, :k] = pred[:, :k]
        buf_clean[:, :k] = clean[:, :k]

        im_raw.set_data(buf_raw)
        im_pred.set_data(buf_pred)
        im_clean.set_data(buf_clean)

        for cur in cursors:
            cur.set_xdata([t_now, t_now])
        wave_cursor.set_xdata([t_now, t_now])

        line_raw.set_data(time_axis[:k], noisy[ch, :k])
        line_clean.set_data(time_axis[:k], clean[ch, :k])
        line_pred.set_data(time_axis[:k], pred[ch, :k])

        # Cumulative metrics up to current packet k
        c_seg = clean[:, :k].reshape(1, -1)
        n_seg = noisy[:, :k].reshape(1, -1)
        p_seg = pred[:, :k].reshape(1, -1)
        m_raw = compute_metrics(c_seg, n_seg, n_seg)
        m_dl = compute_metrics(c_seg, n_seg, p_seg)

        label = "COMPLETE" if is_done else f"STREAMING  {k:3d}/{num_t}"
        txt_status.set_text(f"{label}   ({t_now:.2f} s)")
        txt_snr.set_text(f"SNR: {m_raw['snr_out_db']:+.2f} → {m_dl['snr_out_db']:+.2f} dB  ({m_dl['delta_snr_db']:+.2f})")
        txt_rmse.set_text(f"RMSE: {m_raw['rmse']:.3f} → {m_dl['rmse']:.3f}")
        txt_corr.set_text(f"Corr: {m_raw['corr']:.3f} → {m_dl['corr']:.3f}")

        if is_done:
            txt_pipeline.set_text(
                f"Done — full unseen sample denoised.  ΔSNR {m_dl['delta_snr_db']:+.2f} dB,  "
                f"RMSE reduced {(1 - m_dl['rmse'] / (m_raw['rmse'] + 1e-8)) * 100:.1f}%,  Correlation {m_dl['corr']:.3f}."
            )

        return (im_raw, im_pred, im_clean, line_raw, line_clean, line_pred, wave_cursor,
                txt_status, txt_snr, txt_rmse, txt_corr, txt_pipeline, *cursors)

    print(f"Rendering {total_frames} frames ({total_frames / args.fps:.1f}s @ {args.fps} fps)...", flush=True)
    anim = FuncAnimation(fig, update, frames=total_frames, interval=1000 / args.fps, blit=False)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_ffmpeg = _configure_ffmpeg(matplotlib)
    if out_path.suffix.lower() == ".mp4" and has_ffmpeg:
        writer = FFMpegWriter(
            fps=args.fps,
            codec="libx264",
            bitrate=2800,
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        anim.save(str(out_path), writer=writer, dpi=100)
        print(f"Saved MP4 animation -> {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    elif out_path.suffix.lower() == ".mp4" and not has_ffmpeg:
        gif_path = out_path.with_suffix(".gif")
        print("ffmpeg not found. Saving GIF fallback instead.", flush=True)
        print("To export MP4, run:  .\\.venv\\Scripts\\pip.exe install imageio-ffmpeg", flush=True)
        anim.save(str(gif_path), writer=PillowWriter(fps=min(args.fps, 15)), dpi=85)
        print(f"Saved GIF fallback -> {gif_path}", flush=True)
    else:
        anim.save(str(out_path), writer=PillowWriter(fps=min(args.fps, 15)), dpi=90)
        print(f"Saved animation -> {out_path}", flush=True)

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
