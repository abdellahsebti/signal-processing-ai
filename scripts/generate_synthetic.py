"""Generate paired synthetic (noisy, clean) 1D signals for filter training & benchmarking."""

import argparse
from pathlib import Path
import numpy as np


def generate_clean_signal(rng: np.random.Generator, length: int, fs: float) -> tuple[np.ndarray, str]:
    t = np.arange(length) / fs
    sig_type = rng.choice(["multitone", "chirp", "am_fm", "pulse_train", "ecg_like"])

    if sig_type == "multitone":
        n_tones = rng.integers(2, 6)
        sig = np.zeros(length, dtype=np.float32)
        for _ in range(n_tones):
            freq = rng.uniform(1.0, fs * 0.18)
            amp = rng.uniform(0.3, 1.0)
            phase = rng.uniform(0, 2 * np.pi)
            sig += amp * np.sin(2 * np.pi * freq * t + phase)
    elif sig_type == "chirp":
        f0 = rng.uniform(1.0, fs * 0.08)
        f1 = rng.uniform(f0 + 5.0, fs * 0.25)
        phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / (length / fs) * t**2)
        sig = np.sin(phase)
    elif sig_type == "am_fm":
        fc = rng.uniform(8.0, fs * 0.15)
        fm = rng.uniform(0.5, 4.0)
        mod = 0.5 + 0.5 * np.sin(2 * np.pi * fm * t)
        sig = mod * np.sin(2 * np.pi * fc * t + 2.0 * np.sin(2 * np.pi * fm * 0.5 * t))
    elif sig_type == "pulse_train":
        sig = np.zeros(length, dtype=np.float32)
        n_pulses = rng.integers(3, 10)
        centers = rng.uniform(0.05, 0.95, size=n_pulses) * (length / fs)
        for c in centers:
            width = rng.uniform(0.008, 0.03)
            amp = rng.uniform(0.6, 1.4)
            sig += amp * np.exp(-0.5 * ((t - c) / width) ** 2)
    else:  # ecg_like
        sig = np.zeros(length, dtype=np.float32)
        hr_hz = rng.uniform(0.9, 1.8)
        period = 1.0 / hr_hz
        beats = np.arange(0, length / fs, period)
        for b in beats:
            sig += 0.15 * np.exp(-0.5 * ((t - (b - 0.16)) / 0.025) ** 2)   # P
            sig -= 0.15 * np.exp(-0.5 * ((t - (b - 0.035)) / 0.012) ** 2)  # Q
            sig += 1.00 * np.exp(-0.5 * ((t - b) / 0.012) ** 2)            # R
            sig -= 0.25 * np.exp(-0.5 * ((t - (b + 0.035)) / 0.014) ** 2)  # S
            sig += 0.30 * np.exp(-0.5 * ((t - (b + 0.22)) / 0.045) ** 2)   # T

    std = np.std(sig) + 1e-8
    sig = (sig - np.mean(sig)) / std
    return sig.astype(np.float32), sig_type


def add_corruptions(
    rng: np.random.Generator, clean: np.ndarray, fs: float, snr_db: float
) -> tuple[np.ndarray, list[str]]:
    length = len(clean)
    t = np.arange(length) / fs
    noise = np.zeros(length, dtype=np.float32)
    applied = []

    # 1. White Gaussian noise
    noise += rng.normal(0, 1.0, size=length).astype(np.float32)
    applied.append("white")

    # 2. Optional 50 Hz or 60 Hz powerline hum
    if rng.random() < 0.6:
        hum_f = rng.choice([50.0, 60.0])
        if hum_f < fs * 0.45:
            phase = rng.uniform(0, 2 * np.pi)
            noise += rng.uniform(0.5, 1.2) * np.sin(2 * np.pi * hum_f * t + phase)
            applied.append(f"hum_{int(hum_f)}hz")

    # 3. Optional baseline drift
    if rng.random() < 0.5:
        drift_f = rng.uniform(0.1, 0.7)
        phase = rng.uniform(0, 2 * np.pi)
        noise += rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * drift_f * t + phase)
        applied.append("baseline_drift")

    # 4. Optional impulsive spikes
    if rng.random() < 0.3:
        n_spikes = rng.integers(1, 6)
        idx = rng.integers(0, length, size=n_spikes)
        noise[idx] += rng.choice([-1.0, 1.0], size=n_spikes) * rng.uniform(2.0, 5.0, size=n_spikes)
        applied.append("spikes")

    # Scale total noise to exact target SNR
    sig_power = np.mean(clean**2) + 1e-12
    noise_power = np.mean(noise**2) + 1e-12
    target_noise_power = sig_power / (10 ** (snr_db / 10.0))
    noise_scaled = noise * np.sqrt(target_noise_power / noise_power)
    return (clean + noise_scaled).astype(np.float32), applied


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic paired 1D signal dataset.")
    parser.add_argument("--samples", type=int, default=5000, help="Number of signal pairs to generate.")
    parser.add_argument("--length", type=int, default=2048, help="Samples per window.")
    parser.add_argument("--fs", type=float, default=500.0, help="Sampling frequency in Hz.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/synthetic/synthetic_signals.npz")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    clean_arr = np.zeros((args.samples, args.length), dtype=np.float32)
    noisy_arr = np.zeros((args.samples, args.length), dtype=np.float32)
    snr_arr = np.zeros(args.samples, dtype=np.float32)
    types_arr = []

    for i in range(args.samples):
        clean, sig_type = generate_clean_signal(rng, args.length, args.fs)
        snr_db = float(rng.uniform(-5.0, 20.0))
        noisy, _ = add_corruptions(rng, clean, args.fs, snr_db)
        clean_arr[i] = clean
        noisy_arr[i] = noisy
        snr_arr[i] = snr_db
        types_arr.append(sig_type)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        clean=clean_arr,
        noisy=noisy_arr,
        snr_db=snr_arr,
        sig_type=np.array(types_arr),
        fs=np.float32(args.fs),
    )
    print(f"Saved {args.samples} pairs ({args.length} samples @ {args.fs} Hz) -> {out_path}")


if __name__ == "__main__":
    main()
