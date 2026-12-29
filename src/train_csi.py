"""CUDA-enabled multi-channel ResUNet1D trainer for through-wall Wi-Fi CSI filtering.

Examples:
  # Instant synthetic multi-subcarrier Wi-Fi CSI (30 subcarriers x 256 packets) on CUDA
  python -m src.train_csi --mode synthetic_csi --train-samples 20000 --val-samples 2000 --epochs 20 --batch-size 64

  # Real SenseFi UT-HAR dataset (90 channels x 250 packets)
  python -m src.train_csi --mode real_ut_har --ut-har-train data/raw/csi/UT_HAR/data/X_train.csv --ut-har-val data/raw/csi/UT_HAR/data/X_test.csv --epochs 25
"""

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.ntu_fi import RealNTUFiDenoisingDataset
from src.datasets.synthetic_csi import RealUTHarDenoisingDataset, SyntheticCSIDataset
from src.datasets.unified_csi import UnifiedCSIDataset
from src.dsp.csi_filters import classical_csi_baseline
from src.losses.hybrid_loss import HybridSignalLoss
from src.metrics.signal_metrics import compute_metrics
from src.models.unet1d import ResUNet1D
from src.models.unet1d_pro import ResUNet1DPro
from src.models.unet2d import ResUNet2D
from src.models.unet2d_pro import ResUNet2DPro


def select_device(require_cuda: bool) -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        name = torch.cuda.get_device_name(0)
        print(f"Using CUDA GPU: {name}", flush=True)
        return torch.device("cuda")
    if require_cuda:
        raise RuntimeError(
            "CUDA is not available in this Python environment.\n"
            "Install CUDA-enabled PyTorch in .venv with:\n"
            "  pip uninstall -y torch torchaudio\n"
            "  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124\n"
            "Then verify: python -c \"import torch; print(torch.cuda.is_available())\""
        )
    print("WARNING: CUDA not found — falling back to CPU.", flush=True)
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description="Train multi-channel ResUNet1D on Wi-Fi CSI signals.")
    parser.add_argument("--mode", choices=["synthetic_csi", "real_ut_har", "real_ntu_fi", "unified_csi"], default="unified_csi")
    parser.add_argument("--subcarriers", type=int, default=30, help="Number of CSI channels (synthetic_csi only).")
    parser.add_argument("--target-channels", type=int, default=90, help="Unified channel count for unified_csi mode.")
    parser.add_argument("--time-len", type=int, default=256)
    parser.add_argument("--synthetic-mix", type=int, default=2000, help="Extra synthetic CSI samples mixed into unified_csi train.")
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--train-samples", type=int, default=20000)
    parser.add_argument("--val-samples", type=int, default=2000)
    parser.add_argument("--ut-har-train", type=str, default="data/raw/csi/UT_HAR/data/X_train.csv")
    parser.add_argument("--ut-har-val", type=str, default="data/raw/csi/UT_HAR/data/X_val.csv")
    parser.add_argument(
        "--ntu-train",
        nargs="+",
        default=["data/raw/csi/NTU-Fi_HAR/train_amp", "data/raw/csi/NTU-Fi-HumanID/train_amp"],
        help="One or more NTU-Fi train directories containing .mat files.",
    )
    parser.add_argument(
        "--ntu-val",
        nargs="+",
        default=["data/raw/csi/NTU-Fi_HAR/test_amp", "data/raw/csi/NTU-Fi-HumanID/test_amp"],
        help="One or more NTU-Fi val/test directories containing .mat files.",
    )
    parser.add_argument(
        "--widar-train",
        nargs="*",
        default=["data/raw/csi/Widardata/train"],
        help="One or more Widar train directories containing .csv files (pass empty flag to disable).",
    )
    parser.add_argument(
        "--widar-val",
        nargs="*",
        default=["data/raw/csi/Widardata/test"],
        help="One or more Widar val/test directories containing .csv files (pass empty flag to disable).",
    )
    parser.add_argument(
        "--widar-max",
        type=int,
        default=0,
        help="Optional cap on Widar samples per split (0 = use all Widar CSVs).",
    )
    parser.add_argument("--arch", choices=["resunet1d", "resunet1d_pro", "resunet2d", "resunet2d_pro"], default="resunet1d_pro")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--resume", type=str, default="", help="Path to a saved .pt checkpoint to fine-tune from.")
    parser.add_argument("--out", type=str, default="", help="Optional output checkpoint path (defaults to checkpoints/csi_<mode>_best.pt).")
    parser.add_argument("--num-workers", type=int, default=0, help="Use 0 on Windows if multiprocessing is slow.")
    parser.add_argument("--require-cuda", action="store_true", help="Fail immediately if CUDA is unavailable.")
    parser.add_argument("--hard-aug", action="store_true", help="Enable hard corruptions (dropout, fan clutter, AGC step, 2-person overlap, hell stack).")
    parser.add_argument("--corr-weight", type=float, default=0.0, help="Weight for Pearson correlation shape loss (1 - r).")
    parser.add_argument("--grad-weight", type=float, default=0.0, help="Weight for 2D time+subcarrier gradient edge loss.")
    parser.add_argument("--mask-loss-weight", type=float, default=0.0, help="Extra L1 weight on dropped/dead zero cells (e.g. 2.0).")
    parser.add_argument("--mask-channel", action="store_true", help="Add 4th binary valid-data mask channel (ResUNet2DPro only; new runs only).")
    parser.add_argument("--noise-gate", action="store_true", help="Add SNR-aware scalar residual gate (ResUNet2DPro only; new runs only).")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA weight decay (0 to disable).")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm (0 to disable).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = select_device(args.require_cuda)
    use_amp = device.type == "cuda"

    if args.mode == "synthetic_csi":
        train_ds = SyntheticCSIDataset(args.train_samples, args.subcarriers, args.time_len, args.fs, args.seed)
        val_ds = SyntheticCSIDataset(args.val_samples, args.subcarriers, args.time_len, args.fs, args.seed + 1_000_000)
        in_channels = args.subcarriers
        fs = args.fs
    elif args.mode == "unified_csi":
        train_ds = UnifiedCSIDataset(
            ut_har_path=args.ut_har_train,
            ntu_dirs=args.ntu_train,
            widar_dirs=args.widar_train,
            widar_max_samples=args.widar_max,
            synthetic_count=args.synthetic_mix,
            target_channels=args.target_channels,
            target_time=args.time_len,
            fs=args.fs,
            seed=args.seed,
            dynamic_noise=True,
            hard_aug=args.hard_aug,
        )
        val_ds = UnifiedCSIDataset(
            ut_har_path=args.ut_har_val,
            ntu_dirs=args.ntu_val,
            widar_dirs=args.widar_val,
            widar_max_samples=max(0, args.widar_max // 4) if args.widar_max > 0 else 0,
            synthetic_count=max(200, args.synthetic_mix // 4),
            target_channels=args.target_channels,
            target_time=args.time_len,
            fs=args.fs,
            seed=args.seed + 1_000_000,
            dynamic_noise=False,
            hard_aug=args.hard_aug,
        )
        in_channels = args.target_channels
        fs = args.fs
    elif args.mode == "real_ntu_fi":
        train_ds = RealNTUFiDenoisingDataset(args.ntu_train, seed=args.seed, dynamic_noise=True)
        val_ds = RealNTUFiDenoisingDataset(args.ntu_val, seed=args.seed + 1_000_000, dynamic_noise=False)
        sample_x, _ = train_ds[0]
        in_channels = int(sample_x.shape[0])
        fs = args.fs
    else:
        train_ds = RealUTHarDenoisingDataset(Path(args.ut_har_train), seed=args.seed, dynamic_noise=True)
        val_ds = RealUTHarDenoisingDataset(Path(args.ut_har_val), seed=args.seed + 1_000_000, dynamic_noise=False)
        in_channels = train_ds.clean.shape[1]
        fs = args.fs

    print(f"Mode: {args.mode} | Arch: {args.arch} | Channels: {in_channels} | Train: {len(train_ds):,} | Val: {len(val_ds):,}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )

    if args.arch == "resunet1d_pro":
        model = ResUNet1DPro(in_channels=in_channels, base_channels=args.base_channels).to(device)
    elif args.arch == "resunet2d_pro":
        model = ResUNet2DPro(
            in_channels=in_channels,
            base_channels=args.base_channels,
            use_mask_channel=args.mask_channel,
            use_noise_gate=args.noise_gate,
        ).to(device)
    elif args.arch == "resunet2d":
        model = ResUNet2D(in_channels=in_channels, base_channels=args.base_channels).to(device)
    else:
        model = ResUNet1D(in_channels=in_channels, base_channels=args.base_channels).to(device)
    print(f"{args.arch} parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    criterion = HybridSignalLoss(
        time_weight=1.0,
        stft_weight=0.25,
        corr_weight=args.corr_weight,
        grad_weight=args.grad_weight,
        mask_weight=args.mask_loss_weight,
    )
    print(
        f"Loss weights -> time=1.0 | stft=0.25 | corr={args.corr_weight} | grad={args.grad_weight} | mask={args.mask_loss_weight}",
        flush=True,
    )
    print(
        f"Stability -> ema_decay={args.ema_decay} | grad_clip={args.grad_clip} | mask_ch={args.mask_channel} | noise_gate={args.noise_gate}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.out:
        best_path = Path(args.out)
        best_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        ckpt_dir = Path("checkpoints")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / f"csi_{args.mode}_best.pt"
    meta_path = best_path.with_suffix(".json")

    def _save_meta(epoch_num: int, tr_loss: float | None, v_loss: float) -> None:
        meta_path.write_text(
            json.dumps(
                {
                    "checkpoint": str(best_path),
                    "arch": args.arch,
                    "epoch": epoch_num,
                    "train_loss": round(tr_loss, 6) if tr_loss is not None else None,
                    "val_loss": round(v_loss, 6),
                    "ema_decay": args.ema_decay,
                    "grad_clip": args.grad_clip,
                    "mask_channel": args.mask_channel,
                    "noise_gate": args.noise_gate,
                    "mask_loss_weight": args.mask_loss_weight,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    best_val_loss = float("inf")
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        model.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))
        print(f"Resumed weights from: {resume_path}", flush=True)
        model.eval()
        init_val_loss = 0.0
        with torch.no_grad():
            for bx, by in tqdm(val_loader, desc="Baseline [val]", leave=False):
                bx = bx.to(device, non_blocking=use_amp)
                by = by.to(device, non_blocking=use_amp)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(bx)
                    init_val_loss += criterion(pred, by, noisy=bx).item() * bx.size(0)
        best_val_loss = init_val_loss / len(val_ds)
        print(f"Initial resumed val loss: {best_val_loss:.4f}", flush=True)
        if best_path.resolve() != resume_path.resolve() and not best_path.exists():
            torch.save(model.state_dict(), best_path)
            _save_meta(0, None, best_val_loss)

    ema_model = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [train]", leave=False)
        for bx, by in train_bar:
            bx = bx.to(device, non_blocking=use_amp)
            by = by.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(bx)
                loss = criterion(pred, by, noisy=bx)
            scaler.scale(loss).backward()
            if args.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if ema_model is not None:
                d = args.ema_decay
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(d).add_(p, alpha=1.0 - d)
                    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                        b_ema.copy_(b)

            train_loss += loss.item() * bx.size(0)
            train_bar.set_postfix(loss=f"{loss.item():.4f}")
        train_loss /= len(train_ds)
        scheduler.step()

        eval_model = ema_model if ema_model is not None else model
        eval_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [val]  ", leave=False)
            for bx, by in val_bar:
                bx = bx.to(device, non_blocking=use_amp)
                by = by.to(device, non_blocking=use_amp)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = eval_model(bx)
                    v_loss = criterion(pred, by, noisy=bx).item()
                val_loss += v_loss * bx.size(0)
                val_bar.set_postfix(loss=f"{v_loss:.4f}")
        val_loss /= len(val_ds)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(eval_model.state_dict(), best_path)
            _save_meta(epoch, train_loss, val_loss)
            marker = "  *saved*"

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train={train_loss:.4f} | val={val_loss:.4f} | {time.time() - t0:.1f}s{marker}", flush=True)

    # Benchmark best checkpoint vs Classical CSI Sanitization on up to 200 validation matrices
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    eval_n = min(200, len(val_ds))
    raw_list, clean_list, dl_list, dsp_list = [], [], [], []
    with torch.no_grad():
        for i in range(eval_n):
            bx, by = val_ds[i]
            inp = bx.unsqueeze(0).to(device)
            pred = model(inp).squeeze(0).cpu().numpy()
            raw_np = bx.numpy()
            clean_np = by.numpy()
            dsp_np = classical_csi_baseline(raw_np, fs=fs)
            raw_list.append(raw_np.reshape(-1))
            clean_list.append(clean_np.reshape(-1))
            dl_list.append(pred.reshape(-1))
            dsp_list.append(dsp_np.reshape(-1))

    raw_arr = np.stack(raw_list)
    clean_arr = np.stack(clean_list)
    dsp_arr = np.stack(dsp_list)
    dl_arr = np.stack(dl_list)

    raw_m = compute_metrics(clean_arr, raw_arr, raw_arr)
    dsp_m = compute_metrics(clean_arr, raw_arr, dsp_arr)
    dl_m = compute_metrics(clean_arr, raw_arr, dl_arr)

    print(f"\n=== Wi-Fi CSI Validation Benchmark ({args.mode}) ===", flush=True)
    print(f"Raw CSI        | SNR={raw_m['snr_out_db']:+6.2f} dB | RMSE={raw_m['rmse']:.4f} | Corr={raw_m['corr']:.4f}", flush=True)
    print(f"Classical DSP  | SNR={dsp_m['snr_out_db']:+6.2f} dB (dSNR={dsp_m['delta_snr_db']:+5.2f} dB) | RMSE={dsp_m['rmse']:.4f} | Corr={dsp_m['corr']:.4f}", flush=True)
    print(f"{args.arch:<14} | SNR={dl_m['snr_out_db']:+6.2f} dB (dSNR={dl_m['delta_snr_db']:+5.2f} dB) | RMSE={dl_m['rmse']:.4f} | Corr={dl_m['corr']:.4f}", flush=True)
    print(f"Best checkpoint -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
