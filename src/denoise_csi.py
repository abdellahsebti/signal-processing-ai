"""Standalone Wi-Fi CSI denoiser CLI for collaborators and external users.

Default checkpoint: checkpoints/csi_2d_pro_stage3_best.pt (ResUNet2DPro, base_channels=64).

Supports:
  - .npy  (2D array (C, T) or (T, C))
  - .csv  (comma-separated matrix, auto-transposed if rows > cols and cols == 90)
  - .mat  (loads 'CSIamp' or the first 2D/3D numeric array)

Handles both single windows (<= 256 packets) and long continuous streams using
50% overlapping Hann-window blending via src.infer_stream.denoise_long_csi.

Examples:
  # Denoise a single CSI file and save a .npy + before/after PNG plot
  python -m src.denoise_csi --input my_csi.npy --output denoised.npy --plot

  # Denoise a MATLAB file on CPU explicitly
  python -m src.denoise_csi --input sample.mat --output clean.npy --device cpu

  # Use the lightweight ResUNet2D checkpoint instead
  python -m src.denoise_csi --input my_csi.csv --output clean.npy `
      --checkpoint checkpoints/csi_unified_2d_hard_best.pt `
      --arch resunet2d --base-channels 32
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

from src.infer_stream import denoise_long_csi
from src.models.unet1d import ResUNet1D
from src.models.unet1d_pro import ResUNet1DPro
from src.models.unet2d import ResUNet2D
from src.models.unet2d_pro import ResUNet2DPro


def build_model(
    arch: str,
    in_channels: int,
    base_channels: int,
    device: torch.device,
) -> torch.nn.Module:
    if arch == "resunet2d_pro":
        return ResUNet2DPro(in_channels=in_channels, base_channels=base_channels).to(device)
    if arch == "resunet2d":
        return ResUNet2D(in_channels=in_channels, base_channels=base_channels).to(device)
    if arch == "resunet1d_pro":
        return ResUNet1DPro(in_channels=in_channels, base_channels=base_channels).to(device)
    if arch == "resunet1d":
        return ResUNet1D(in_channels=in_channels, base_channels=base_channels).to(device)
    raise ValueError(f"Unsupported architecture: {arch}")


def load_csi_file(path: Path) -> np.ndarray:
    """Load a CSI amplitude matrix as float32 with shape (C, T)."""
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(path).astype(np.float32)
    elif ext == ".csv":
        arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
    elif ext == ".mat":
        mat = sio.loadmat(str(path))
        if "CSIamp" in mat:
            arr = np.asarray(mat["CSIamp"], dtype=np.float32)
        else:
            candidates = [
                v for k, v in mat.items()
                if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim in (2, 3)
            ]
            if not candidates:
                raise ValueError(f"No 2D/3D numeric array found in {path}")
            arr = candidates[0].astype(np.float32)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Use .npy, .csv, or .mat.")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D CSI matrix (C, T), got shape {arr.shape}")

    # Auto-orient to (channels, time): if rows look like time (e.g. 250x90), transpose
    if arr.shape[0] > arr.shape[1] and arr.shape[1] in (30, 56, 64, 90, 114, 342):
        arr = arr.T
    return arr


def _resize_channels(arr: np.ndarray, target_c: int) -> np.ndarray:
    c, t = arr.shape
    if c == target_c:
        return arr
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    out = F.interpolate(x, size=(target_c, t), mode="bilinear", align_corners=False)
    return out.squeeze(0).squeeze(0).numpy().astype(np.float32)


def _normalize(arr: np.ndarray) -> tuple[np.ndarray, float]:
    centered = arr - arr.mean(axis=-1, keepdims=True)
    std = float(centered.std()) + 1e-8
    return (centered / std).astype(np.float32), std


def _save_plot(raw: np.ndarray, clean: np.ndarray, out_png: Path, sub_idx: int) -> None:
    import matplotlib.pyplot as plt

    sub = min(max(0, sub_idx), clean.shape[0] - 1)
    vmax = float(np.percentile(np.abs(raw), 98)) or 1.0

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), constrained_layout=True)
    axes[0, 0].imshow(raw, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0, 0].set_title("Input CSI (Normalized)")
    axes[0, 0].set_ylabel("Subcarrier")

    axes[0, 1].imshow(clean, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0, 1].set_title("Denoised CSI (ResUNet2DPro Stage 3)")

    gs = axes[1, 0].get_gridspec()
    axes[1, 0].remove()
    axes[1, 1].remove()
    ax_w = fig.add_subplot(gs[1, :])
    ax_w.plot(raw[sub], color="#9CA3AF", linewidth=1.1, label="Input")
    ax_w.plot(clean[sub], color="#7A2E2E", linewidth=1.7, label="Denoised")
    ax_w.set_title(f"Subcarrier #{sub} Waveform")
    ax_w.set_xlabel("Packet Index")
    ax_w.legend(loc="upper right", frameon=False)
    ax_w.grid(alpha=0.25)

    fig.savefig(out_png, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def denoise_csi_file(
    input_path: Path,
    output_path: Path,
    checkpoint: Path,
    arch: str = "resunet2d_pro",
    base_channels: int = 64,
    target_channels: int = 90,
    window: int = 256,
    overlap: float = 0.5,
    device_str: str = "auto",
    no_normalize: bool = False,
    restore_scale: bool = False,
    plot: bool = False,
    subcarrier: int = 45,
) -> np.ndarray:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    raw_orig = load_csi_file(input_path)
    orig_c, orig_t = raw_orig.shape
    arr = _resize_channels(raw_orig, target_channels)

    if no_normalize:
        model_in = arr
        scale = 1.0
    else:
        model_in, scale = _normalize(arr)

    model = build_model(arch, target_channels, base_channels, device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    print(
        f"Loaded {checkpoint.name} ({arch}, base={base_channels}) on {device} | "
        f"Input: ({orig_c}, {orig_t}) -> Processing: ({target_channels}, {orig_t})",
        flush=True,
    )

    denoised = denoise_long_csi(
        model,
        model_in,
        window=window,
        overlap=overlap,
        device=device,
    )

    if restore_scale and not no_normalize:
        denoised = denoised * scale

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        np.savetxt(output_path, denoised, delimiter=",", fmt="%.6f")
    else:
        np.save(output_path, denoised)
    print(f"Saved denoised CSI -> {output_path} | shape={denoised.shape}", flush=True)

    if plot:
        out_png = output_path.with_suffix(".png")
        _save_plot(model_in, denoised, out_png, sub_idx=subcarrier)
        print(f"Saved comparison plot -> {out_png}", flush=True)

    return denoised


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone Wi-Fi CSI denoiser using ResUNet2DPro Stage 3."
    )
    parser.add_argument("--input", "-i", type=str, required=True, help="Input CSI file (.npy, .csv, or .mat).")
    parser.add_argument("--output", "-o", type=str, default="", help="Output file (.npy or .csv). Defaults to <input>_denoised.npy.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/csi_2d_pro_stage3_best.pt",
        help="Path to model checkpoint (.pt).",
    )
    parser.add_argument(
        "--arch",
        choices=["resunet2d_pro", "resunet2d", "resunet1d_pro", "resunet1d"],
        default="resunet2d_pro",
    )
    parser.add_argument("--base-channels", type=int, default=64, help="64 for ResUNet2DPro, 32 for ResUNet2D.")
    parser.add_argument("--target-channels", type=int, default=90)
    parser.add_argument("--window", type=int, default=256, help="Sliding window length in packets.")
    parser.add_argument("--overlap", type=float, default=0.5, help="Overlap ratio in [0.0, 0.9) for long captures.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no-normalize", action="store_true", help="Skip DC removal and unit-std normalization.")
    parser.add_argument("--restore-scale", action="store_true", help="Multiply denoised output back by input std.")
    parser.add_argument("--plot", action="store_true", help="Save a before/after PNG alongside the output file.")
    parser.add_argument("--subcarrier", type=int, default=45, help="Subcarrier index for waveform plot.")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}_denoised.npy")

    denoise_csi_file(
        input_path=in_path,
        output_path=out_path,
        checkpoint=Path(args.checkpoint),
        arch=args.arch,
        base_channels=args.base_channels,
        target_channels=args.target_channels,
        window=args.window,
        overlap=args.overlap,
        device_str=args.device,
        no_normalize=args.no_normalize,
        restore_scale=args.restore_scale,
        plot=args.plot,
        subcarrier=args.subcarrier,
    )


if __name__ == "__main__":
    main()
