"""Per-dataset benchmark evaluating Raw CSI, Classical DSP baseline, and trained PyTorch models.

Scores each dataset separately (no Widar dilution) using exact project metrics:
  - SNR (dB), ΔSNR (dB), RMSE, PRD (%), Pearson Correlation

Usage examples (PowerShell):
  python -m src.eval_csi --checkpoint checkpoints\\csi_unified_csi_best.pt --arch resunet1d_pro
  python -m src.eval_csi --checkpoint checkpoints\\csi_unified_2d_best.pt --arch resunet2d --max-samples 300
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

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


def _first_existing(candidates: list[str]) -> str | None:
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def _eval_dataset(
    name: str,
    ds: UnifiedCSIDataset,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    max_samples: int,
    fs: float,
    skip_dsp: bool,
) -> dict:
    n_total = len(ds)
    n_eval = min(n_total, max_samples) if max_samples > 0 else n_total
    indices = list(range(n_eval))
    subset = torch.utils.data.Subset(ds, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

    raw_snrs, dsp_snrs, dl_snrs = [], [], []
    raw_rmses, dsp_rmses, dl_rmses = [], [], []
    raw_corrs, dsp_corrs, dl_corrs = [], [], []
    raw_prds, dsp_prds, dl_prds = [], [], []

    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for noisy_b, clean_b in loader:
            pred_b = model(noisy_b.to(device)).cpu().numpy()
            noisy_np = noisy_b.numpy()
            clean_np = clean_b.numpy()

            for c, n, p in zip(clean_np, noisy_np, pred_b):
                c_flat = c.reshape(1, -1)
                n_flat = n.reshape(1, -1)
                p_flat = p.reshape(1, -1)

                m_raw = compute_metrics(c_flat, n_flat, n_flat)
                m_dl = compute_metrics(c_flat, n_flat, p_flat)

                raw_snrs.append(m_raw["snr_out_db"])
                raw_rmses.append(m_raw["rmse"])
                raw_corrs.append(m_raw["corr"])
                raw_prds.append(m_raw["prd_pct"])

                dl_snrs.append(m_dl["snr_out_db"])
                dl_rmses.append(m_dl["rmse"])
                dl_corrs.append(m_dl["corr"])
                dl_prds.append(m_dl["prd_pct"])

                if not skip_dsp:
                    dsp_out = classical_csi_baseline(n, fs=fs)
                    m_dsp = compute_metrics(c_flat, n_flat, dsp_out.reshape(1, -1))
                    dsp_snrs.append(m_dsp["snr_out_db"])
                    dsp_rmses.append(m_dsp["rmse"])
                    dsp_corrs.append(m_dsp["corr"])
                    dsp_prds.append(m_dsp["prd_pct"])

    elapsed = time.time() - t0
    raw_snr_m = float(np.mean(raw_snrs))
    dl_snr_m = float(np.mean(dl_snrs))

    result = {
        "dataset": name,
        "samples": n_eval,
        "total_available": n_total,
        "elapsed_s": round(elapsed, 2),
        "raw": {
            "snr_db": round(raw_snr_m, 4),
            "rmse": round(float(np.mean(raw_rmses)), 4),
            "prd_pct": round(float(np.mean(raw_prds)), 2),
            "corr": round(float(np.mean(raw_corrs)), 4),
        },
        "dl": {
            "snr_db": round(dl_snr_m, 4),
            "delta_snr_db": round(dl_snr_m - raw_snr_m, 4),
            "rmse": round(float(np.mean(dl_rmses)), 4),
            "prd_pct": round(float(np.mean(dl_prds)), 2),
            "corr": round(float(np.mean(dl_corrs)), 4),
        },
    }
    if not skip_dsp:
        dsp_snr_m = float(np.mean(dsp_snrs))
        result["dsp"] = {
            "snr_db": round(dsp_snr_m, 4),
            "delta_snr_db": round(dsp_snr_m - raw_snr_m, 4),
            "rmse": round(float(np.mean(dsp_rmses)), 4),
            "prd_pct": round(float(np.mean(dsp_prds)), 2),
            "corr": round(float(np.mean(dsp_corrs)), 4),
        }
    return result


def _print_table(results: list[dict], arch: str, checkpoint: str, skip_dsp: bool) -> None:
    print(f"\n=== Evaluation Summary | {arch} | {checkpoint} ===")
    header = f"{'Dataset':<18} {'N':>5} | {'Raw SNR':>8} {'Raw RMSE':>8} {'Raw r':>6}"
    if not skip_dsp:
        header += f" | {'DSP dSNR':>8} {'DSP RMSE':>8} {'DSP r':>6}"
    header += f" | {'DL SNR':>8} {'DL dSNR':>8} {'DL RMSE':>8} {'DL r':>6} {'Time':>6}"
    print(header)
    print("-" * len(header))

    for r in results:
        raw, dl = r["raw"], r["dl"]
        line = f"{r['dataset']:<18} {r['samples']:>5} | {raw['snr_db']:>+8.2f} {raw['rmse']:>8.4f} {raw['corr']:>6.4f}"
        if not skip_dsp:
            dsp = r["dsp"]
            line += f" | {dsp['delta_snr_db']:>+8.2f} {dsp['rmse']:>8.4f} {dsp['corr']:>6.4f}"
        line += f" | {dl['snr_db']:>+8.2f} {dl['delta_snr_db']:>+8.2f} {dl['rmse']:>8.4f} {dl['corr']:>6.4f} {r['elapsed_s']:>5.1f}s"
        print(line)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark trained CSI models per dataset vs Classical DSP.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--arch", choices=["resunet2d_pro", "resunet2d", "resunet1d_pro", "resunet1d"], required=True)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--target-channels", type=int, default=90)
    parser.add_argument("--time-len", type=int, default=256)
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=250, help="Max samples per dataset (0 = all).")
    parser.add_argument("--seed", type=int, default=999, help="Fixed noise seed for reproducible fair comparison.")
    parser.add_argument("--skip-dsp", action="store_true", help="Skip classical DSP baseline for faster runs.")
    parser.add_argument("--out", type=str, default="", help="Optional JSON output path.")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Arch: {args.arch} | Checkpoint: {ckpt_path}", flush=True)

    model = _build_model(args.arch, args.target_channels, args.base_channels, device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    datasets: list[tuple[str, UnifiedCSIDataset]] = []

    ut_har_test = _first_existing([
        "data/raw/csi/UT_HAR/data/X_test.npy",
        "data/raw/csi/UT_HAR/data/X_test.csv",
    ])
    if ut_har_test:
        datasets.append((
            "UT-HAR (test)",
            UnifiedCSIDataset(
                ut_har_path=ut_har_test, ntu_dirs=None, widar_dirs=None, synthetic_count=0,
                target_channels=args.target_channels, target_time=args.time_len, fs=args.fs,
                seed=args.seed, dynamic_noise=False,
            ),
        ))

    ntu_har_test = _first_existing([
        "data/raw/csi/NTU-Fi_HAR/test_amp",
        "data/raw/csi/NTU-Fi_HAR/test",
    ])
    if ntu_har_test:
        datasets.append((
            "NTU-Fi_HAR",
            UnifiedCSIDataset(
                ut_har_path=None, ntu_dirs=[ntu_har_test], widar_dirs=None, synthetic_count=0,
                target_channels=args.target_channels, target_time=args.time_len, fs=args.fs,
                seed=args.seed + 1000, dynamic_noise=False,
            ),
        ))

    ntu_id_test = _first_existing([
        "data/raw/csi/NTU-Fi-HumanID/test_amp",
        "data/raw/csi/NTU-Fi-HumanID/test",
    ])
    if ntu_id_test:
        datasets.append((
            "NTU-Fi-HumanID",
            UnifiedCSIDataset(
                ut_har_path=None, ntu_dirs=[ntu_id_test], widar_dirs=None, synthetic_count=0,
                target_channels=args.target_channels, target_time=args.time_len, fs=args.fs,
                seed=args.seed + 2000, dynamic_noise=False,
            ),
        ))

    widar_test = _first_existing([
        "data/raw/csi/Widardata/test",
        "data/raw/csi/widar/test",
    ])
    if widar_test:
        datasets.append((
            "Widardata (test)",
            UnifiedCSIDataset(
                ut_har_path=None, ntu_dirs=None, widar_dirs=[widar_test],
                widar_max_samples=args.max_samples if args.max_samples > 0 else 0,
                synthetic_count=0,
                target_channels=args.target_channels, target_time=args.time_len, fs=args.fs,
                seed=args.seed + 3000, dynamic_noise=False,
            ),
        ))

    datasets.append((
        "Synthetic",
        UnifiedCSIDataset(
            ut_har_path=None, ntu_dirs=None, widar_dirs=None,
            synthetic_count=args.max_samples if args.max_samples > 0 else 250,
            target_channels=args.target_channels, target_time=args.time_len, fs=args.fs,
            seed=args.seed + 4000, dynamic_noise=False,
        ),
    ))

    results = []
    for name, ds in datasets:
        print(f"\nEvaluating {name}...", flush=True)
        res = _eval_dataset(
            name=name, ds=ds, model=model, device=device,
            batch_size=args.batch_size, max_samples=args.max_samples,
            fs=args.fs, skip_dsp=args.skip_dsp,
        )
        results.append(res)

    _print_table(results, args.arch, str(ckpt_path), args.skip_dsp)

    out_path = Path(args.out) if args.out else Path("checkpoints") / f"eval_{args.arch}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(ckpt_path),
        "arch": args.arch,
        "seed": args.seed,
        "max_samples": args.max_samples,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON results to: {out_path}")


if __name__ == "__main__":
    main()
