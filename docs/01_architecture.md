# Architecture & Filtering Strategy (Through-Wall Wi-Fi CSI)

## Core Idea

Train a modular PyTorch model that filters noisy **Wi-Fi Channel State Information (CSI)** from commodity routers/NICs (or ESP32 boards) to reveal weak human reflections behind walls—preserving motion, walking, fall, and breathing signatures while stripping away RF clutter and hardware noise.

Unlike single-channel audio or ECG, Wi-Fi CSI is a **multi-channel matrix** shaped:
- **Unified tensor shape:** `(90, 256)` — `(subcarriers, packets/time)`, power-of-2 time length for clean U-Net pooling.
- **2D / frequency view:** 2D subcarrier × time amplitude matrices and centered 2D FFT Doppler × spatial-frequency spectra.

## Noise Sources Targeted

1. **Static multipath clutter**: strong constant reflections from walls, floors, and furniture that drown out small moving targets.
2. **Phase & slow amplitude drift**: Carrier Frequency Offset (CFO), Sampling Frequency Offset (SFO), and low-frequency wander.
3. **Burst / impulsive spikes & AGC jumps**: sudden hardware gain changes and competing Wi-Fi interference.
4. **Wall-attenuation thermal noise**: very low SNR after passing through brick or concrete.
5. **Hard out-of-distribution interference** (tested in `src/stress_test_csi.py`): in-band fan clutter, 25% packet dropout, and overlapping second-person reflections.

## End-to-End Pipeline

1. **Classical DSP Sanitization (`src/dsp/`)** — deterministic preprocessing & baseline:
   - **Static clutter subtraction** (per-subcarrier mean removal).
   - **Hampel filter** across time per subcarrier to remove impulsive AGC spikes.
   - **Phase unwrapping & linear calibration** across subcarriers (`sanitize_phase`).
   - **Zero-phase Butterworth bandpass** (`0.15–20.0 Hz` by default at `100 Hz` sampling rate).
2. **Data & Noise Augmentation (`src/datasets/`)**:
   - **Unified cross-hardware dataset (`unified_csi.py`)**: merges `UT-HAR`, `NTU-Fi_HAR`, `NTU-Fi-HumanID`, `Widardata` BVP CSVs, and on-the-fly synthetic Wi-Fi CSI, resizing all inputs to `(90, 256)` with DC offset removal prior to normalization.
   - **Dynamic noise (`dynamic_noise=True`)** during training redraws noise each epoch; validation stays deterministic (`dynamic_noise=False`).
   - **Hard augmentations (`--hard-aug`)**: lower AWGN floor (`−8 dB`), **12% clean identity pass-through** (prevents over-smoothing spotless CSI), 5–45% packet dropout bursts, 10–35% dead subcarrier bands, in-band fan/AC clutter (`1.0–1.8 Hz` + harmonic), sweeping BLE/FM chirp jammers (`0.5–2 → 15–40 Hz`), mid-window AGC gain steps (`1.4×–2.2×`), non-linear ADC saturation clipping, **2-person & 3-person crowd overlap** (`30%` total; half with a 3rd person), and stacked "hell mode" corruption (`25%`).
3. **Deep Learning Models (`src/models/`)**:
   - **`ResUNet1D`**: multi-channel 1D Residual U-Net baseline (`C=1` synthetic or `C=90` real).
   - **`ResUNet1DPro`**: scaled 1D Residual U-Net trained across unified multi-hardware CSI (`checkpoints/csi_unified_csi_best.pt`).
   - **`ResUNet2D`** (`src/models/unet2d.py`): 2D Residual U-Net (`3,109,025` params at `base_channels=32`) using `Conv2d` + `GroupNorm` + `SiLU` + `SEBlock2D` with residual noise prediction (`x - pred_noise`).
   - **`ResUNet2DPro`** (`src/models/unet2d_pro.py`): upgraded 2D Residual U-Net (`14,527,537` params at `base_channels=64`, `55.46 MB`) adding **3-channel physics-informed inputs** (`[raw, ∂x/∂t, ∂x/∂c]`) and **`BottleneckAttention2D`** (pre-norm multi-head self-attention with 2D sinusoidal positional encoding). Supports optional `--mask-channel` (4th binary valid-data mask channel) and `--noise-gate` (SNR-aware scalar residual gate `x - g * pred_noise`) for new training runs.
4. **Hybrid Loss (`src/losses/hybrid_loss.py`) & Training Stability (`src/train_csi.py`)**:
   - `HybridSignalLoss` combines `time_weight * L1` (with optional `--mask-loss-weight` to up-weight dropped/dead zero cells) + `stft_weight * MultiResSTFT` + optional `corr_weight * (1 - PearsonCorr)` (in `float32` for AMP stability) + optional `grad_weight * 2DGradientL1`.
   - Optimized with `AdamW(weight_decay=1e-4)`, `CosineAnnealingLR`, `fp16` AMP, **EMA shadow weights** (`--ema-decay 0.999`), and **gradient clipping** (`--grad-clip 1.0`), saving a `<checkpoint>.json` sidecar log on every new best checkpoint.
5. **Evaluation, Streaming Inference & Visualization**:
   - **`src/eval_csi.py`**: per-dataset benchmark (`UT-HAR`, `NTU-Fi_HAR`, `NTU-Fi-HumanID`, `Widardata`, `Synthetic`) comparing Raw vs. Classical DSP vs. AI model (`SNR`, `ΔSNR`, `RMSE`, `PRD%`, Pearson `corr`).
   - **`src/infer_stream.py`**: `denoise_long_csi()` — sliding 256-packet windows with **50% overlap and Hann-window blending** to eliminate edge artifacts on continuous streams.
   - **`src/stress_test_csi.py`**: 13 scenarios across `--suite standard|hard_hell|all` (6 standard + `Clean Pass-Through` + 6 Tier-2 brutal scenarios) with JSON, PNG summary, and live-sweeping MP4 reel.
   - **`src/visualize_2d.py` & `src/animate_csi.py`**: static 2D/2D-FFT/3D plots and live packet-by-packet MP4 demo on real unseen `UT-HAR` samples.
