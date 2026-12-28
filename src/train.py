"""Clean training & benchmarking script for ResUNet1D (no plotting).

Benchmarks Raw vs. Classical DSP vs. ResUNet1D on the validation split
and saves checkpoints/resunet1d_best.pt.
"""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from scripts.generate_synthetic import add_corruptions, generate_clean_signal
from src.dsp.filters import classical_baseline
from src.losses.hybrid_loss import HybridSignalLoss
from src.metrics.signal_metrics import compute_metrics
from src.models.unet1d import ResUNet1D


def generate_fast_data(n: int, length: int = 2048, fs: float = 500.0, seed: int = 42):
    print(f"Generating {n:,} synthetic pairs in RAM (length={length}, fs={fs} Hz)...", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    clean = np.zeros((n, length), dtype=np.float32)
    noisy = np.zeros((n, length), dtype=np.float32)
    for i in range(n):
        c, _ = generate_clean_signal(rng, length, fs)
        snr = float(rng.uniform(-5.0, 20.0))
        x, _ = add_corruptions(rng, c, fs, snr)
        clean[i] = c
        noisy[i] = x
    print(f"Generated {n:,} pairs in {time.time() - t0:.1f}s", flush=True)
    split = int(0.9 * n)
    return noisy[:split], clean[:split], noisy[split:], clean[split:], fs


def load_data(npz_path: Path, max_samples: int, seed: int):
    print(f"Loading {npz_path} (large .npz files can take 1-2 min to decompress)...", flush=True)
    t0 = time.time()
    data = np.load(npz_path)
    clean = data["clean"]
    noisy = data["noisy"]
    fs = float(data["fs"]) if "fs" in data else 500.0
    total = len(clean)
    print(f"Loaded {total:,} pairs ({clean.shape[1]} samples @ {fs} Hz) in {time.time() - t0:.1f}s", flush=True)

    rng = np.random.default_rng(seed)
    n = min(total, max_samples) if max_samples > 0 else total
    idx = rng.permutation(total)[:n]
    clean = clean[idx].astype(np.float32)
    noisy = noisy[idx].astype(np.float32)
    del data

    split = int(0.9 * n)
    return noisy[:split], clean[:split], noisy[split:], clean[split:], fs


def main():
    parser = argparse.ArgumentParser(description="Train & benchmark ResUNet1D.")
    parser.add_argument("--data", type=str, default="data/synthetic/synthetic_signals.npz")
    parser.add_argument("--fast-synthetic", action="store_true", help="Generate synthetic pairs directly in RAM.")
    parser.add_argument("--max-samples", type=int, default=20000, help="Subset size (0 = all when loading .npz).")
    parser.add_argument("--length", type=int, default=2048, help="Window length for --fast-synthetic.")
    parser.add_argument("--fs", type=float, default=500.0, help="Sampling rate for --fast-synthetic.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    if args.fast_synthetic:
        n_gen = args.max_samples if args.max_samples > 0 else 5000
        x_train, y_train, x_val, y_val, fs = generate_fast_data(n_gen, args.length, args.fs, args.seed)
    else:
        x_train, y_train, x_val, y_val, fs = load_data(Path(args.data), args.max_samples, args.seed)

    print(f"Train pairs: {len(x_train):,} | Val pairs: {len(x_val):,}", flush=True)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train).unsqueeze(1), torch.from_numpy(y_train).unsqueeze(1)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val).unsqueeze(1), torch.from_numpy(y_val).unsqueeze(1)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = ResUNet1D(in_channels=1, base_channels=args.base_channels).to(device)
    print(f"ResUNet1D parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    criterion = HybridSignalLoss(time_weight=1.0, stft_weight=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "resunet1d_best.pt"
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [train]", leave=False)
        for bx, by in train_bar:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(bx)
                loss = criterion(pred, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * bx.size(0)
            train_bar.set_postfix(loss=f"{loss.item():.4f}")
        train_loss /= len(x_train)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [val]  ", leave=False)
            for bx, by in val_bar:
                bx, by = bx.to(device), by.to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(bx)
                    v_loss = criterion(pred, by).item()
                    val_loss += v_loss * bx.size(0)
                    val_bar.set_postfix(loss=f"{v_loss:.4f}")
        val_loss /= len(x_val)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_path)
            marker = "  *saved*"

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train={train_loss:.4f} | val={val_loss:.4f} | {time.time() - t0:.1f}s{marker}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    eval_n = min(500, len(x_val))
    ex, ey = x_val[:eval_n], y_val[:eval_n]

    preds = []
    with torch.no_grad():
        for i in range(0, eval_n, args.batch_size):
            bx = torch.from_numpy(ex[i:i + args.batch_size]).unsqueeze(1).to(device)
            preds.append(model(bx).squeeze(1).cpu().numpy())
    dl_out = np.concatenate(preds, axis=0)
    dsp_out = np.stack([classical_baseline(sig, fs=fs) for sig in ex], axis=0)

    raw_m = compute_metrics(ey, ex, ex)
    dsp_m = compute_metrics(ey, ex, dsp_out)
    dl_m = compute_metrics(ey, ex, dl_out)

    print("\n=== Validation Benchmark (Raw vs Classical DSP vs ResUNet1D) ===", flush=True)
    print(f"Raw Input      | SNR={raw_m['snr_out_db']:+6.2f} dB | RMSE={raw_m['rmse']:.4f} | Corr={raw_m['corr']:.4f}", flush=True)
    print(f"Classical DSP  | SNR={dsp_m['snr_out_db']:+6.2f} dB (dSNR={dsp_m['delta_snr_db']:+5.2f} dB) | RMSE={dsp_m['rmse']:.4f} | Corr={dsp_m['corr']:.4f}", flush=True)
    print(f"ResUNet1D (DL) | SNR={dl_m['snr_out_db']:+6.2f} dB (dSNR={dl_m['delta_snr_db']:+5.2f} dB) | RMSE={dl_m['rmse']:.4f} | Corr={dl_m['corr']:.4f}", flush=True)


if __name__ == "__main__":
    main()
