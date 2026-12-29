"""Extreme-interference stress test for Wi-Fi CSI denoising models vs. Classical DSP.

Tests trained models on real unseen UT-HAR CSI samples corrupted by 6 brutal,
non-linear and in-band interference scenarios where classical filters struggle:
  1. extreme_awgn       : Severe broadband thermal noise (-6 dB SNR)
  2. inband_fan_clutter : Periodic 1.2 Hz + 2.4 Hz fan harmonics inside motion band
  3. agc_step_bursts    : Mid-window 2.2x AGC gain jump + dense burst spikes
  4. packet_dropout     : 25% contiguous & random dropped packets (zeroed columns)
  5. two_person_overlap : A second real UT-HAR person mixed at 0.7x (same frequency band)
  6. full_hell_mode     : ALL of the above combined simultaneously

Saves:
  - JSON summary : checkpoints/stress_test_<arch>.json
  - Summary PNG  : checkpoints/stress_test_<arch>.png
  - Live MP4 reel: checkpoints/stress_test_<arch>.mp4 (auto-opened on Windows)

Usage (PowerShell):
  .\.venv\Scripts\python.exe -m src.stress_test_csi --checkpoint checkpoints\csi_unified_2d_best.pt --arch resunet2d
  .\.venv\Scripts\python.exe -m src.stress_test_csi --checkpoint checkpoints\csi_unified_csi_best.pt --arch resunet1d_pro
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

from src.datasets.unified_csi import UnifiedCSIDataset
from src.dsp.csi_filters import classical_csi_baseline
from src.metrics.signal_metrics import compute_metrics
from src.models.unet1d import ResUNet1D
from src.models.unet1d_pro import ResUNet1DPro
from src.models.unet2d import ResUNet2D
from src.models.unet2d_pro import ResUNet2DPro


def _build_model(arch: str, in_channels: int, base_channels: int, device: torch.device) -> torch.nn.Module:
    if arch == "resunet2d_pro":
        return ResUNet2DPro(in_channels=in_channels, base_channels=base_channels).to(device)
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


def _center_norm(arr: np.ndarray) -> np.ndarray:
    c = arr - arr.mean(axis=-1, keepdims=True)
    return (c / (float(c.std()) + 1e-8)).astype(np.float32)


def _add_awgn_snr(rng: np.random.Generator, sig: np.ndarray, target_snr_db: float) -> np.ndarray:
    p_sig = float(np.mean(sig ** 2)) + 1e-12
    noise_std = np.sqrt(p_sig / (10.0 ** (target_snr_db / 10.0)))
    return (sig + rng.normal(0.0, noise_std, size=sig.shape)).astype(np.float32)


def _add_inband_fan(rng: np.random.Generator, sig: np.ndarray, fs: float, amp: float = 0.85) -> np.ndarray:
    c, t = sig.shape
    tt = np.arange(t, dtype=np.float32) / fs
    f0 = float(rng.uniform(1.0, 1.8))
    phase = float(rng.uniform(0.0, 2 * np.pi))
    spatial = np.cos(np.linspace(0.0, 3.0 * np.pi, c, dtype=np.float32) + float(rng.uniform(0, np.pi)))
    env = 0.75 + 0.25 * np.sin(2 * np.pi * 0.35 * tt)
    wave = env * (np.sin(2 * np.pi * f0 * tt + phase) + 0.45 * np.sin(2 * np.pi * (2 * f0) * tt + 0.7))
    return (sig + amp * np.outer(spatial, wave)).astype(np.float32)


def _add_agc_step_and_bursts(rng: np.random.Generator, sig: np.ndarray, step_gain: float = 2.2, n_spikes: int = 12) -> np.ndarray:
    c, t = sig.shape
    out = sig.copy()
    cut = int(rng.integers(t // 3, (2 * t) // 3))
    out[:, cut:] *= step_gain
    out[:, cut:] += float(rng.choice([-1.0, 1.0])) * 0.65
    ti = rng.integers(0, t, size=n_spikes)
    signs = rng.choice([-1.0, 1.0], size=n_spikes).astype(np.float32)
    mags = rng.uniform(3.0, 6.0, size=n_spikes).astype(np.float32)
    out[:, ti] += signs * mags
    return out.astype(np.float32)


def _add_packet_dropout(rng: np.random.Generator, sig: np.ndarray, drop_frac: float = 0.25) -> np.ndarray:
    _, t = sig.shape
    out = sig.copy()
    target_drops = int(t * drop_frac)
    dropped = 0
    while dropped < target_drops:
        if rng.random() < 0.6:
            w = int(rng.integers(5, 13))
            s = int(rng.integers(0, max(1, t - w)))
            out[:, s:s + w] = 0.0
            dropped += w
        else:
            s = int(rng.integers(0, t))
            out[:, s] = 0.0
            dropped += 1
    return out.astype(np.float32)


def _add_dead_subcarriers(rng: np.random.Generator, sig: np.ndarray, dead_frac: float = 0.30) -> np.ndarray:
    c, _ = sig.shape
    out = sig.copy()
    target = max(1, int(c * dead_frac))
    dead = 0
    while dead < target:
        band = int(rng.integers(3, 10))
        start = int(rng.integers(0, max(1, c - band)))
        out[start:start + band, :] = 0.0
        dead += band
    return out.astype(np.float32)


def _add_chirp_jammer(rng: np.random.Generator, sig: np.ndarray, fs: float, amp: float = 0.90) -> np.ndarray:
    c, t = sig.shape
    tt = np.arange(t, dtype=np.float32) / fs
    f0 = float(rng.uniform(0.5, 2.0))
    f1 = float(rng.uniform(18.0, 40.0))
    dur = max(float(tt[-1]), 1e-6)
    phase = 2.0 * np.pi * (f0 * tt + 0.5 * (f1 - f0) * (tt ** 2) / dur) + float(rng.uniform(0, 2 * np.pi))
    spatial = np.cos(np.linspace(0.0, 4.0 * np.pi, c, dtype=np.float32) + float(rng.uniform(0, np.pi)))
    return (sig + amp * np.outer(spatial, np.sin(phase))).astype(np.float32)


def _add_saturation_clip(sig: np.ndarray, gain: float = 2.6, limit: float = 1.1) -> np.ndarray:
    return np.clip(sig * gain, -limit, limit).astype(np.float32)


def _corrupt(
    scenario: str,
    rng: np.random.Generator,
    clean: np.ndarray,
    other_person: np.ndarray,
    third_person: np.ndarray,
    fs: float,
) -> np.ndarray:
    noisy = clean.copy()
    if scenario == "clean_passthrough":
        pass
    elif scenario == "extreme_awgn":
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=-6.0)
    elif scenario == "inband_fan_clutter":
        noisy = _add_inband_fan(rng, noisy, fs=fs, amp=0.95)
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=6.0)
    elif scenario == "agc_step_bursts":
        noisy = _add_agc_step_and_bursts(rng, noisy, step_gain=2.2, n_spikes=12)
    elif scenario == "packet_dropout":
        noisy = _add_packet_dropout(rng, noisy, drop_frac=0.25)
    elif scenario == "two_person_overlap":
        noisy = noisy + 0.70 * other_person
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=8.0)
    elif scenario == "full_hell_mode":
        noisy = noisy + 0.45 * other_person
        noisy = _add_inband_fan(rng, noisy, fs=fs, amp=0.70)
        noisy = _add_agc_step_and_bursts(rng, noisy, step_gain=1.8, n_spikes=10)
        noisy = _add_packet_dropout(rng, noisy, drop_frac=0.15)
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=-4.0)
    elif scenario == "dead_subcarriers_30pct":
        noisy = _add_dead_subcarriers(rng, noisy, dead_frac=0.30)
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=6.0)
    elif scenario == "ble_chirp_jammer":
        noisy = _add_chirp_jammer(rng, noisy, fs=fs, amp=0.90)
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=4.0)
    elif scenario == "extreme_dropout_50pct":
        noisy = _add_packet_dropout(rng, noisy, drop_frac=0.50)
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=8.0)
    elif scenario == "saturation_clipping":
        noisy = _add_agc_step_and_bursts(rng, noisy, step_gain=1.9, n_spikes=10)
        noisy = _add_saturation_clip(noisy, gain=2.6, limit=1.1)
    elif scenario == "triple_overlap_crowd":
        noisy = noisy + 0.60 * other_person + 0.45 * third_person
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=6.0)
    elif scenario == "ultra_hell_mode":
        noisy = noisy + 0.50 * other_person
        noisy = _add_chirp_jammer(rng, noisy, fs=fs, amp=0.80)
        noisy = _add_dead_subcarriers(rng, noisy, dead_frac=0.20)
        noisy = _add_agc_step_and_bursts(rng, noisy, step_gain=2.0, n_spikes=15)
        noisy = _add_saturation_clip(noisy, gain=1.8, limit=2.2)
        noisy = _add_packet_dropout(rng, noisy, drop_frac=0.30)
        noisy = _add_awgn_snr(rng, noisy, target_snr_db=-8.0)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return (noisy - noisy.mean(axis=-1, keepdims=True)).astype(np.float32)


STANDARD_SCENARIOS = [
    ("extreme_awgn", "Extreme AWGN (-6 dB)"),
    ("inband_fan_clutter", "In-band Fan Clutter"),
    ("agc_step_bursts", "AGC Step + 12 Bursts"),
    ("packet_dropout", "25% Packet Dropout"),
    ("two_person_overlap", "2-Person Overlap"),
    ("full_hell_mode", "FULL HELL MODE"),
]

HARD_HELL_SCENARIOS = [
    ("clean_passthrough", "Clean Pass-Through"),
    ("dead_subcarriers_30pct", "30% Dead Subcarriers"),
    ("ble_chirp_jammer", "BLE Chirp Jammer"),
    ("extreme_dropout_50pct", "50% Packet Dropout"),
    ("saturation_clipping", "ADC Saturation Clip"),
    ("triple_overlap_crowd", "3-Person Crowd"),
    ("ultra_hell_mode", "ULTRA HELL MODE"),
]

SCENARIOS = STANDARD_SCENARIOS


def _save_summary_plot(
    results: list[dict],
    hell_example: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    arch: str,
    fs: float,
    out_png: Path,
) -> None:
    BG = "#FFFFFF"
    INK = "#111111"
    MUTED = "#525252"
    RULE = "#D4D4CE"
    DSP_COL = "#6B7280"
    DL_COL = "#991B1B"

    noisy, dsp_out, dl_out, clean = hell_example
    num_ch, num_t = clean.shape
    t_ax = np.arange(num_t, dtype=np.float32) / fs
    ch = min(45, num_ch - 1)
    vmax = float(np.percentile(np.abs(clean), 99.0)) * 1.25

    fig = plt.figure(figsize=(14.0, 8.6), dpi=130, facecolor=BG)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.1, 0.9, 1.05], hspace=0.48, wspace=0.18,
                  left=0.055, right=0.975, top=0.87, bottom=0.07)

    fig.text(0.055, 0.935, f"Extreme Interference Stress Test — {arch}", fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.055, 0.902, "Real unseen UT-HAR CSI  |  Classical DSP (clutter → Hampel → Butterworth) vs. Deep Learning",
             fontsize=10.2, color=MUTED)
    fig.text(0.975, 0.935, "Abdellah Sebti", fontsize=11, fontweight="bold", color=INK, ha="right")

    panels = [
        (noisy, "Hell Mode Input", MUTED),
        (dsp_out, "Classical DSP", DSP_COL),
        (dl_out, f"AI Model ({arch})", DL_COL),
        (clean, "Clean Target", INK),
    ]
    for col, (mat, title, tcol) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(mat, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                  extent=[0, t_ax[-1], 0, num_ch], interpolation="nearest")
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=tcol, loc="left", pad=6)
        ax.set_xlabel("Time (s)", fontsize=8.5, color=MUTED)
        ax.tick_params(labelsize=8, colors=MUTED)
        if col == 0:
            ax.set_ylabel("Subcarrier #", fontsize=9, color=INK)
        else:
            ax.set_yticklabels([])
        for sp in ax.spines.values():
            sp.set_color(RULE)

    ax_w = fig.add_subplot(gs[1, :])
    ax_w.plot(t_ax, noisy[ch], color="#A3A3A3", linewidth=0.95, alpha=0.85, label="Hell Mode raw input")
    ax_w.plot(t_ax, dsp_out[ch], color=DSP_COL, linewidth=1.1, alpha=0.9, label="Classical DSP")
    ax_w.plot(t_ax, clean[ch], color=INK, linewidth=1.35, linestyle="--", label="Clean target")
    ax_w.plot(t_ax, dl_out[ch], color=DL_COL, linewidth=1.85, label=f"AI ({arch})")
    y_lim = min(6.0, max(float(np.percentile(np.abs(noisy[ch]), 98.5)), float(np.max(np.abs(clean[ch]))) * 1.4)) * 1.15
    ax_w.set_ylim(-y_lim, y_lim)
    ax_w.set_xlim(0, t_ax[-1])
    ax_w.grid(axis="y", color=RULE, linewidth=0.7)
    ax_w.set_title(f"Subcarrier #{ch} — FULL HELL MODE (noise + fan + AGC jump + bursts + 15% dropout + 2nd person)",
                   fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=6)
    ax_w.set_ylabel("Amp.", fontsize=9, color=INK)
    ax_w.set_xlabel("Time (s)", fontsize=8.8, color=MUTED)
    ax_w.tick_params(labelsize=8.2, colors=MUTED)
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)
    ax_w.spines["left"].set_color(RULE)
    ax_w.spines["bottom"].set_color(RULE)
    ax_w.legend(loc="upper right", ncol=4, fontsize=8.3, frameon=True, facecolor=BG, edgecolor=RULE)

    ax_b = fig.add_subplot(gs[2, :])
    labels = [r["label"] for r in results]
    dsp_d = [r["dsp"]["delta_snr_db"] for r in results]
    dl_d = [r["dl"]["delta_snr_db"] for r in results]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax_b.bar(x - w / 2, dsp_d, width=w, color=DSP_COL, label="Classical DSP ΔSNR (dB)")
    b2 = ax_b.bar(x + w / 2, dl_d, width=w, color=DL_COL, label=f"AI ({arch}) ΔSNR (dB)")
    ax_b.axhline(0, color=INK, linewidth=1.2)
    ax_b.grid(axis="y", color=RULE, linewidth=0.7)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=9, color=INK, fontweight="bold")
    ax_b.set_ylabel("ΔSNR vs Raw (dB)", fontsize=9.2, color=INK)
    ax_b.set_title("SNR Gain (ΔSNR, higher is better) — positive beats raw, negative makes signal worse",
                   fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax_b.tick_params(axis="y", labelsize=8.5, colors=MUTED)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color(RULE)
    ax_b.spines["bottom"].set_color(RULE)
    ax_b.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor=BG, edgecolor=RULE)

    for bars, col in [(b1, DSP_COL), (b2, DL_COL)]:
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.25 if h >= 0 else -0.25
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}",
                      ha="center", va=va, fontsize=8.1, fontweight="bold", color=col)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=130, facecolor=BG)
    plt.close(fig)


def _configure_ffmpeg() -> bool:
    if shutil.which("ffmpeg"):
        return True
    try:
        import imageio_ffmpeg  # type: ignore
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            matplotlib.rcParams["animation.ffmpeg_path"] = exe
            return True
    except Exception:
        pass
    return False


def _save_stress_video(
    examples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    arch: str,
    fs: float,
    out_mp4: Path,
    fps: int = 24,
) -> Path:
    """Render a live-sweeping MP4 reel across all 6 stress-test scenarios."""
    BG = "#FFFFFF"
    INK = "#111111"
    MUTED = "#525252"
    RULE = "#D4D4CE"
    DSP_COL = "#6B7280"
    DL_COL = "#991B1B"

    clean0 = examples[0][4]
    num_ch, num_t = clean0.shape
    t_ax = np.arange(num_t, dtype=np.float32) / fs
    ch = min(45, num_ch - 1)
    vmax = float(np.percentile(np.abs(clean0), 99.0)) * 1.25
    y_lim = 4.8

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.18, 0.92, 0.30], hspace=0.45, wspace=0.14,
                  left=0.055, right=0.975, top=0.835, bottom=0.055)

    fig.text(0.055, 0.935, f"Extreme Stress Test Reel — {arch}", fontsize=17, fontweight="bold", color=INK)
    txt_sub = fig.text(0.055, 0.892, "", fontsize=10.8, fontweight="bold", color=DL_COL)
    fig.text(0.975, 0.935, "Abdellah Sebti", fontsize=11, fontweight="bold", color=INK, ha="right")
    fig.add_artist(plt.Line2D([0.055, 0.975], [0.875, 0.875], color=INK, linewidth=1.4, transform=fig.transFigure))

    empty = np.full_like(clean0, np.nan)
    ims = []
    cursors = []
    titles = [("1. Corrupted Input", MUTED), ("2. Classical DSP", DSP_COL), (f"3. AI ({arch})", DL_COL), ("4. Clean Target", INK)]
    for col, (title, tcol) in enumerate(titles):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor("#F4F4F0")
        im = ax.imshow(empty, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=[0, t_ax[-1], 0, num_ch], interpolation="nearest")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=tcol, loc="left", pad=7)
        ax.set_xlabel("Time (s)", fontsize=8.5, color=MUTED)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.axhline(ch, color=INK, linestyle=":", linewidth=0.8, alpha=0.55)
        cur = ax.axvline(0.0, color=INK, linewidth=1.4)
        if col == 0:
            ax.set_ylabel("Subcarrier #", fontsize=9, color=INK)
        else:
            ax.set_yticklabels([])
        for sp in ax.spines.values():
            sp.set_color(RULE)
        ims.append(im)
        cursors.append(cur)

    ax_w = fig.add_subplot(gs[1, :])
    ax_w.set_xlim(0, t_ax[-1])
    ax_w.set_ylim(-y_lim, y_lim)
    ax_w.grid(axis="y", color=RULE, linewidth=0.7)
    ax_w.axhline(0, color=RULE, linewidth=0.9)
    ax_w.set_title(f"Live Subcarrier #{ch} Waveform (unseen UT-HAR sample #0)",
                   fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=7)
    ax_w.set_ylabel("Amp.", fontsize=9, color=INK)
    ax_w.set_xlabel("Time (s)", fontsize=8.8, color=MUTED)
    ax_w.tick_params(labelsize=8.2, colors=MUTED)
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)
    ax_w.spines["left"].set_color(RULE)
    ax_w.spines["bottom"].set_color(RULE)

    l_raw, = ax_w.plot([], [], color="#A3A3A3", linewidth=1.0, alpha=0.85, label="Corrupted input")
    l_dsp, = ax_w.plot([], [], color=DSP_COL, linewidth=1.1, alpha=0.9, label="Classical DSP")
    l_clean, = ax_w.plot([], [], color=INK, linewidth=1.25, linestyle="--", label="Clean target")
    l_dl, = ax_w.plot([], [], color=DL_COL, linewidth=2.0, label=f"AI ({arch})")
    w_cur = ax_w.axvline(0.0, color=INK, linewidth=1.3)
    ax_w.legend(loc="upper right", ncol=4, fontsize=8.5, frameon=True, facecolor=BG, edgecolor=RULE)

    ax_m = fig.add_subplot(gs[2, :])
    ax_m.set_axis_off()
    ax_m.add_artist(plt.Line2D([0.0, 1.0], [0.95, 0.95], color=INK, linewidth=1.2, transform=ax_m.transAxes))
    txt_stage = ax_m.text(0.0, 0.56, "", fontsize=10.2, fontweight="bold", color=INK, transform=ax_m.transAxes)
    txt_dsp = ax_m.text(0.30, 0.56, "", fontsize=10.2, fontweight="bold", color=DSP_COL, transform=ax_m.transAxes)
    txt_dl = ax_m.text(0.56, 0.56, "", fontsize=10.6, fontweight="bold", color=DL_COL, transform=ax_m.transAxes)
    txt_foot = ax_m.text(0.0, 0.14, "Real unseen UT-HAR CSI  |  Same-band clutter, AGC jumps, packet drops & overlapping person",
                         fontsize=9.0, color=MUTED, transform=ax_m.transAxes)

    sweep_f = int(round(2.8 * fps))
    hold_f = int(round(0.9 * fps))
    last_hold_f = int(round(2.8 * fps))
    schedule = []
    for idx_s in range(len(examples)):
        hf = last_hold_f if idx_s == len(examples) - 1 else hold_f
        for f in range(sweep_f):
            schedule.append((idx_s, (f + 1) / sweep_f))
        for _ in range(hf):
            schedule.append((idx_s, 1.0))

    def update(frame_idx: int):
        idx_s, frac = schedule[frame_idx]
        label, noisy, dsp_out, dl_out, clean = examples[idx_s]
        k = max(2, int(round(frac * num_t)))
        t_now = t_ax[k - 1]

        for im, mat in zip(ims, [noisy, dsp_out, dl_out, clean]):
            buf = np.full_like(clean, np.nan)
            buf[:, :k] = mat[:, :k]
            im.set_data(buf)
        for cur in cursors:
            cur.set_xdata([t_now, t_now])
        w_cur.set_xdata([t_now, t_now])

        l_raw.set_data(t_ax[:k], noisy[ch, :k])
        l_dsp.set_data(t_ax[:k], dsp_out[ch, :k])
        l_clean.set_data(t_ax[:k], clean[ch, :k])
        l_dl.set_data(t_ax[:k], dl_out[ch, :k])

        cs = clean[:, :k].reshape(1, -1)
        xs = noisy[:, :k].reshape(1, -1)
        ds_ = dsp_out[:, :k].reshape(1, -1)
        ps = dl_out[:, :k].reshape(1, -1)
        mr = compute_metrics(cs, xs, xs)
        md = compute_metrics(cs, xs, ds_)
        ml = compute_metrics(cs, xs, ps)

        txt_sub.set_text(f"Scenario {idx_s + 1}/{len(examples)}:  {label}")
        txt_stage.set_text(f"Packet {k:3d}/{num_t}  ({t_now:.2f} s)   Raw: {mr['snr_out_db']:+.1f} dB")
        txt_dsp.set_text(f"DSP dSNR: {md['delta_snr_db']:+.2f} dB  (r={md['corr']:.2f})")
        txt_dl.set_text(f"AI dSNR: {ml['delta_snr_db']:+.2f} dB  |  RMSE {ml['rmse']:.3f}  |  r={ml['corr']:.2f}")
        return (*ims, *cursors, w_cur, l_raw, l_dsp, l_clean, l_dl, txt_sub, txt_stage, txt_dsp, txt_dl, txt_foot)

    print(f"\nRendering stress-test video: {len(schedule)} frames ({len(schedule) / fps:.1f}s @ {fps} fps)...", flush=True)
    anim = FuncAnimation(fig, update, frames=len(schedule), interval=1000 / fps, blit=False)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if _configure_ffmpeg():
        writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=2800,
                              extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        anim.save(str(out_mp4), writer=writer, dpi=100)
        plt.close(fig)
        return out_mp4

    gif_path = out_mp4.with_suffix(".gif")
    print("ffmpeg not found; saving GIF fallback.", flush=True)
    print("For MP4 run:  pip install imageio-ffmpeg", flush=True)
    anim.save(str(gif_path), writer=PillowWriter(fps=min(fps, 12)), dpi=85)
    plt.close(fig)
    return gif_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extreme-interference stress tests on real unseen UT-HAR CSI.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/csi_unified_2d_best.pt")
    parser.add_argument("--arch", choices=["resunet2d_pro", "resunet2d", "resunet1d_pro", "resunet1d"], default="resunet2d")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--ut-har-test", type=str, default="")
    parser.add_argument("--num-samples", type=int, default=60, help="Unseen test samples per scenario.")
    parser.add_argument("--target-channels", type=int, default=90)
    parser.add_argument("--time-len", type=int, default=256)
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--suite",
        choices=["standard", "hard_hell", "all"],
        default="standard",
        help="Stress test suite: standard (6), hard_hell (6 Tier-2 brutal), or all (12).",
    )
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 reel generation.")
    parser.add_argument("--no-show", action="store_true", help="Do not auto-open the saved MP4 after rendering.")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ut_har_path = args.ut_har_test or _first_existing([
        "data/raw/csi/UT_HAR/data/X_test.npy",
        "data/raw/csi/UT_HAR/data/X_test.csv",
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Arch: {args.arch} | Checkpoint: {ckpt_path}", flush=True)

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

    n = min(args.num_samples, len(ds))
    clean_samples = [_center_norm(ds[i][1].numpy()) for i in range(n)]
    other_samples = [_center_norm(ds[(i + len(ds) // 2) % len(ds)][1].numpy()) for i in range(n)]
    third_samples = [_center_norm(ds[(i + len(ds) // 3) % len(ds)][1].numpy()) for i in range(n)]

    model = _build_model(args.arch, args.target_channels, args.base_channels, device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    results = []
    hell_example = None
    video_examples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    if args.suite == "standard":
        scenarios = STANDARD_SCENARIOS
    elif args.suite == "hard_hell":
        scenarios = HARD_HELL_SCENARIOS
    else:
        scenarios = STANDARD_SCENARIOS + HARD_HELL_SCENARIOS

    print(f"\nRunning {len(scenarios)} stress tests ({args.suite}) on {n} unseen UT-HAR samples each...\n", flush=True)
    header = f"{'Scenario':<24} | {'Raw SNR':>8} | {'DSP dSNR':>8} {'DSP r':>6} | {'DL SNR':>8} {'DL dSNR':>8} {'DL RMSE':>8} {'DL r':>6}"
    print(header)
    print("-" * len(header))

    for s_idx, (key, label) in enumerate(scenarios):
        t0 = time.time()
        rng = np.random.default_rng(args.seed + s_idx * 1000)

        noisy_list = [
            _corrupt(key, rng, clean_samples[i], other_samples[i], third_samples[i], args.fs)
            for i in range(n)
        ]
        noisy_batch = torch.from_numpy(np.stack(noisy_list, axis=0)).to(device)

        with torch.no_grad():
            pred_list = model(noisy_batch).cpu().numpy()

        raw_snrs, dsp_snrs, dl_snrs = [], [], []
        raw_rmses, dsp_rmses, dl_rmses = [], [], []
        raw_corrs, dsp_corrs, dl_corrs = [], [], []

        for i in range(n):
            c = clean_samples[i]
            x = noisy_list[i]
            p = pred_list[i]
            d = classical_csi_baseline(x, fs=args.fs)

            mr = compute_metrics(c.reshape(1, -1), x.reshape(1, -1), x.reshape(1, -1))
            md = compute_metrics(c.reshape(1, -1), x.reshape(1, -1), d.reshape(1, -1))
            ml = compute_metrics(c.reshape(1, -1), x.reshape(1, -1), p.reshape(1, -1))

            raw_snrs.append(mr["snr_out_db"])
            raw_rmses.append(mr["rmse"])
            raw_corrs.append(mr["corr"])

            dsp_snrs.append(md["snr_out_db"])
            dsp_rmses.append(md["rmse"])
            dsp_corrs.append(md["corr"])

            dl_snrs.append(ml["snr_out_db"])
            dl_rmses.append(ml["rmse"])
            dl_corrs.append(ml["corr"])

            if i == 0:
                video_examples.append((label, x, d, p, c))
            if key == "ultra_hell_mode" and i == 0:
                hell_example = (x, d, p, c)
            elif key == "full_hell_mode" and i == 0 and hell_example is None:
                hell_example = (x, d, p, c)

        r_snr = float(np.mean(raw_snrs))
        d_snr = float(np.mean(dsp_snrs))
        l_snr = float(np.mean(dl_snrs))

        row = {
            "scenario": key,
            "label": label,
            "samples": n,
            "elapsed_s": round(time.time() - t0, 2),
            "raw": {"snr_db": round(r_snr, 3), "rmse": round(float(np.mean(raw_rmses)), 4), "corr": round(float(np.mean(raw_corrs)), 4)},
            "dsp": {"snr_db": round(d_snr, 3), "delta_snr_db": round(d_snr - r_snr, 3), "rmse": round(float(np.mean(dsp_rmses)), 4), "corr": round(float(np.mean(dsp_corrs)), 4)},
            "dl": {"snr_db": round(l_snr, 3), "delta_snr_db": round(l_snr - r_snr, 3), "rmse": round(float(np.mean(dl_rmses)), 4), "corr": round(float(np.mean(dl_corrs)), 4)},
        }
        results.append(row)

        print(f"{label:<24} | {r_snr:>+8.2f} | {d_snr - r_snr:>+8.2f} {row['dsp']['corr']:>6.3f} | "
              f"{l_snr:>+8.2f} {l_snr - r_snr:>+8.2f} {row['dl']['rmse']:>8.4f} {row['dl']['corr']:>6.3f}", flush=True)

    suffix = "" if args.suite == "standard" else f"_{args.suite}"
    out_json = Path("checkpoints") / f"stress_test_{args.arch}{suffix}.json"
    out_png = Path("checkpoints") / f"stress_test_{args.arch}{suffix}.png"
    out_mp4 = Path("checkpoints") / f"stress_test_{args.arch}{suffix}.mp4"
    out_json.write_text(json.dumps({"checkpoint": str(ckpt_path), "arch": args.arch, "suite": args.suite, "results": results}, indent=2), encoding="utf-8")

    if hell_example is not None:
        _save_summary_plot(results, hell_example, args.arch, args.fs, out_png)

    saved_video: Path | None = None
    if not args.no_video and video_examples:
        saved_video = _save_stress_video(video_examples, args.arch, args.fs, out_mp4, fps=args.fps)

    print(f"\nSaved JSON  -> {out_json}")
    print(f"Saved PNG   -> {out_png}")
    if saved_video is not None:
        print(f"Saved VIDEO -> {saved_video} ({saved_video.stat().st_size / (1024 * 1024):.2f} MB)")
        if not args.no_show and hasattr(os, "startfile"):
            print(f"Opening {saved_video}...", flush=True)
            os.startfile(str(saved_video.resolve()))


if __name__ == "__main__":
    main()
