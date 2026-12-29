# Experiment Results & Checkpoints Log

## Saved Checkpoints (`checkpoints/`)

| File | Size | Architecture | Task |
| --- | ---: | --- | --- |
| `resunet1d_best.pt` | 7.5 MB | `ResUNet1D` (`C=1`, `base=32`, 1,955,841 params) | Generic 1D synthetic denoising |
| `csi_real_ut_har_best.pt` | 17.0 MB | `ResUNet1D` (`C=90`) | Real UT-HAR Wi-Fi CSI denoising |
| `csi_real_ntu_fi_best.pt` | 17.3 MB | `ResUNet1D` (`C=342`) | Real NTU-Fi Wi-Fi CSI denoising |
| `csi_unified_csi_best.pt` | 66.3 MB | `ResUNet1DPro` (`90 × 256`) | Unified cross-hardware CSI (80 ep, best ep 78) |
| `csi_unified_2d_best.pt` | 11.9 MB | `ResUNet2D` (`base=32`, 3,109,025 params) | Unified CSI + Widar BVP (v1 baseline, ep 35/60) |
| `csi_unified_2d_hard_best.pt` | 11.9 MB | `ResUNet2D` (`base=32`, 3,109,025 params) | v2 — fine-tuned with `--hard-aug` |
| `csi_unified_2d_v3_best.pt` | 11.9 MB | `ResUNet2D` (`base=32`, 3,109,025 params) | v3 — `--hard-aug` + 2-person overlap + `corr`/`grad` loss |
| `csi_2d_pro_stage1.pt` | 55.45 MB | `ResUNet2DPro` (`base=64`, physics + attention) | Pro Stage 1 checkpoint (Dec 28, 18:23) |
| `csi_2d_pro_best.pt` | 55.45 MB | `ResUNet2DPro` (`base=64`, physics + attention) | Pro Stage 2 best (Dec 29, 10:30 — training in progress) |

---

## Run 1 — Generic 1D Synthetic Denoising (Baseline)

- **Command:** `python -m src.train --fast-synthetic --max-samples 10000 --epochs 10 --batch-size 64`
- **Device:** CPU (~128.2 s/epoch)
- **Dataset:** 9,000 train / 1,000 val pairs (`length=2048`, `fs=500 Hz`)
- **Final loss (Epoch 10):** `train=0.1634` | `val=0.1680`

| Pipeline | Output SNR | ΔSNR | RMSE | Pearson Corr |
| --- | ---: | ---: | ---: | ---: |
| Raw Input | +7.53 dB | — | 0.5752 | 0.8590 |
| Classical DSP | +5.30 dB | −2.23 dB | 0.6184 | 0.7886 |
| **ResUNet1D (DL)** | **+21.62 dB** | **+14.09 dB** | **0.1252** | **0.9825** |

---

## Run 2 — Real Wi-Fi CSI Denoising (`UT-HAR`, Pre-Fix Baseline)

- **Device:** NVIDIA GeForce RTX 4060 Laptop GPU (~4.0 s/epoch)
- **Dataset:** 3,977 train / 500 val matrices (`90 channels × 250 packets`)
- **Best epoch:** Epoch 24 (`train=0.9326` | `val=0.9330`)

| Pipeline | Output SNR | ΔSNR | RMSE | Pearson Corr |
| --- | ---: | ---: | ---: | ---: |
| Raw CSI | −2.27 dB | — | 1.3269 | 0.0999 |
| Classical DSP | −1.57 dB | +0.70 dB | 1.2172 | 0.0836 |
| **ResUNet1D (DL)** | **+3.28 dB** | **+5.54 dB** | **0.7592** | **0.7434** |

### Upgrades Applied After Run 2
1. Fixed per-subcarrier DC offset mismatch (subtract mean from `clean` before normalizing).
2. Added `dynamic_noise=True` for training so every epoch draws fresh noise realizations while validation stays deterministic.
3. Switched validation split from `X_test.csv` to `X_val.csv`.

---

## Run 3 — Real Wi-Fi CSI Denoising (`UT-HAR`, Post-Fix)

- **Device:** NVIDIA GeForce RTX 4060 Laptop GPU (~3.7 s/epoch)
- **Dataset:** 3,977 train / 496 val matrices (`90 channels × 250 packets`)
- **Best epoch:** Epoch 46 (`train=0.6774` | `val=0.6690`, −28.3% vs Run 2)

| Pipeline | Output SNR | ΔSNR | RMSE | Pearson Corr |
| --- | ---: | ---: | ---: | ---: |
| Raw CSI | +2.16 dB | — | 0.8734 | 0.7621 |
| Classical DSP | −0.28 dB | −2.44 dB | 1.0719 | 0.5343 |
| **ResUNet1D (DL)** | **+5.28 dB** | **+3.12 dB** | **0.6119** | **0.8345** |

---

## Run 4 — Unified Cross-Hardware Wi-Fi CSI (`ResUNet1DPro`)

- **Checkpoint:** `checkpoints/csi_unified_csi_best.pt` (66.3 MB)
- **Dataset:** Merged `UT-HAR` + `NTU-Fi_HAR` + `NTU-Fi-HumanID` + synthetic through-wall CSI (resized to `90 × 256`)
- **Device:** NVIDIA GeForce RTX 4060 Laptop GPU (~31–33 s/epoch, 80 epochs)
- **Best epoch:** Epoch 78 (`train=0.5696` | `val=0.5622`, −16.0% vs Run 3)

| Pipeline | Output SNR | ΔSNR | RMSE | Pearson Corr |
| --- | ---: | ---: | ---: | ---: |
| Raw CSI | +1.55 dB | — | 0.9210 | 0.7465 |
| Classical DSP | −0.25 dB | −1.79 dB | 1.0686 | 0.5632 |
| **ResUNet1DPro (DL)** | **+6.26 dB** | **+4.72 dB** | **0.5375** | **0.8555** |

### Visual Check — Unseen UT-HAR Test Sample `#0` (`before_after_csi.png`)
- **SNR:** `+3.17 dB → +10.41 dB` (**`+7.23 dB`** gain)
- **RMSE:** `0.694 → 0.302` (−56.5%)
- **Pearson Corr:** `0.842 → 0.954`
- Removed 5 sharp vertical AGC burst spikes, suppressed slow left-to-right drift, and pulled the channel `#45` FFT low-frequency drift peak from `~141` down to `~105` (matching clean reference).

---

## Run 5 — Unified 2D Residual U-Net (`ResUNet2D`, In Progress)

- **Checkpoint:** `checkpoints/csi_unified_2d_best.pt` (11.9 MB)
- **Architecture:** `ResUNet2D` (`3,109,025` params, `Conv2d` + `GroupNorm` + `SiLU` + `SEBlock2D`, `base_channels=32`)
- **Dataset:** Merged `UT-HAR` + `NTU-Fi_HAR` + `NTU-Fi-HumanID` + `Widardata` BVP CSVs + synthetic CSI (`90 × 256`)
- **Device:** NVIDIA GeForce RTX 4060 Laptop GPU (`fp16` AMP, ~445 s/epoch, 60 epochs planned)

| Epoch | Train Loss | Val Loss | Time (s) | Checkpoint |
| --- | ---: | ---: | ---: | --- |
| 01 / 60 | 0.2493 | 0.2045 | 990.3 | saved |
| 02 / 60 | 0.1884 | 0.1821 | 453.4 | saved |
| 03 / 60 | 0.1771 | 0.1711 | 489.8 | saved |
| 04 / 60 | 0.1674 | 0.1642 | 441.7 | saved |
| 05 / 60 | 0.1619 | 0.1570 | 441.8 | saved |
| 06 / 60 | 0.1588 | 0.1532 | 444.5 | saved |
| 07 / 60 | 0.1539 | 0.1509 | 439.6 | saved |
| 08 / 60 | 0.1511 | 0.1479 | 441.1 | saved |
| 32 / 60 | 0.1310 | 0.1279 | 443.5 | — |
| 33 / 60 | 0.1306 | 0.1270 | 445.3 | saved |
| 34 / 60 | 0.1303 | 0.1265 | 445.4 | saved |
| **35 / 60** | **0.1300** | **0.1260** | **446.5** | **saved** |

*(Epochs 9–31 were not logged; Epoch 36 was partial at batch `930/1380`.)*

> **Important note on comparability:** `ResUNet2D`'s `val=0.1260` is **not** directly comparable to `ResUNet1DPro`'s `val=0.5622`. The 2D validation split (`~11,040` samples) is heavily weighted toward `Widardata` BVP CSVs (`22 × 20 × 20` resized to `90 × 256`), which are much smoother than raw subcarrier CSI. Run `src/eval_csi.py` and `src/stress_test_csi.py` for an apples-to-apples per-dataset comparison.

---

## Extreme Interference Stress Test — `ResUNet2D` (Unseen `UT-HAR`, 60 samples/scenario)

Verified output from `src/stress_test_csi.py` (`checkpoints/stress_test_resunet2d.json`, `stress_test_resunet2d.png`, `stress_test_resunet2d.mp4`):

| Scenario | Raw SNR | DSP ΔSNR | DSP r | DL SNR | DL ΔSNR | DL RMSE | DL r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extreme AWGN (−6 dB) | −5.98 dB | +0.74 dB | 0.313 | +6.49 dB | **+12.48 dB** | 0.4995 | 0.846 |
| In-band Fan Clutter | +3.42 dB | −3.62 dB | 0.534 | +6.21 dB | **+2.79 dB** | 0.4916 | 0.878 |
| AGC Step + 12 Bursts | −2.17 dB | +0.86 dB | 0.617 | +5.46 dB | **+7.63 dB** | 0.5367 | 0.920 |
| 25% Packet Dropout | +6.44 dB | −5.96 dB | 0.459 | +6.38 dB | **−0.06 dB** | 0.4825 | 0.875 |
| 2-Person Overlap | +1.39 dB | −2.27 dB | 0.499 | +3.54 dB | **+2.15 dB** | 0.6680 | 0.788 |
| **FULL HELL MODE** | **−9.76 dB** | **+1.04 dB** | **0.227** | **+1.77 dB** | **+11.53 dB** | **0.8298** | **0.602** |

---

## Extreme Interference Stress Test — `ResUNet2D` After `--hard-aug` Fine-Tuning (`csi_unified_2d_hard_best.pt`)

Same 60 unseen `UT-HAR` test samples, exact same seed (`2026`), after fine-tuning from `csi_unified_2d_best.pt` with `--hard-aug`:

| Scenario | Raw SNR | DSP ΔSNR | Old DL ΔSNR | **New DL ΔSNR** | New RMSE | New r | Gain vs Old |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extreme AWGN (−6 dB) | −5.98 dB | +0.74 dB | +12.48 dB | **+12.51 dB** | **0.4957** | **0.850** | +0.03 dB |
| In-band Fan Clutter | +3.42 dB | −3.62 dB | +2.79 dB | **+6.25 dB** | **0.3353** | **0.940** | **+3.46 dB** |
| AGC Step + 12 Bursts | −2.17 dB | +0.86 dB | +7.63 dB | **+13.16 dB** | **0.2845** | **0.964** | **+5.53 dB** |
| 25% Packet Dropout | +6.44 dB | −5.96 dB | −0.06 dB | **+3.36 dB** | **0.3337** | **0.939** | **+3.42 dB** |
| 2-Person Overlap | +1.39 dB | −2.27 dB | +2.15 dB | **+2.42 dB** | **0.6480** | **0.792** | +0.27 dB |
| **FULL HELL MODE** | **−9.76 dB** | **+1.04 dB** | **+11.53 dB** | **+12.49 dB** | **0.7405** | **0.691** | **+0.96 dB** |

---

## Phase 3 Validation Benchmark — `ResUNet2D v3` (`csi_unified_2d_v3_best.pt`)

Trained with `--hard-aug` (including 2-person overlap + stacked hell-mode), `--corr-weight 0.25`, `--grad-weight 0.10`, evaluated on the hard-aug `unified_csi` validation split (note: `train_csi.py` prints the hardcoded label `ResUNet1D (DL)`):

| Pipeline | Output SNR | ΔSNR | RMSE | Pearson Corr |
| --- | ---: | ---: | ---: | ---: |
| Raw CSI | −2.98 dB | — | 1.5657 | 0.5996 |
| Classical DSP | −3.08 dB | −0.10 dB | 1.5138 | 0.4484 |
| **`ResUNet2D v3` (DL)** | **+6.68 dB** | **+9.66 dB** | **0.4842** | **0.8614** |

---

### Extreme Interference Stress Test — `ResUNet2D v3` (120 Unseen `UT-HAR` Samples)

| Scenario | Raw SNR | DSP ΔSNR | DSP r | DL SNR | DL ΔSNR | DL RMSE | DL r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extreme AWGN (−6 dB) | −5.98 dB | +0.72 dB | 0.325 | +5.91 dB | **+11.89 dB** | 0.5282 | 0.830 |
| In-band Fan Clutter | +3.40 dB | −3.65 dB | 0.543 | +9.02 dB | **+5.62 dB** | 0.3604 | 0.930 |
| AGC Step + 12 Bursts | −2.26 dB | +0.52 dB | 0.618 | +10.26 dB | **+12.51 dB** | 0.3117 | 0.949 |
| 25% Packet Dropout | +6.45 dB | −5.88 dB | 0.484 | +9.13 dB | **+2.68 dB** | 0.3597 | 0.929 |
| **2-Person Overlap** | +1.39 dB | −2.30 dB | 0.509 | +3.95 dB | **+2.55 dB** | **0.6377** | 0.785 |
| **FULL HELL MODE** | −9.80 dB | +1.01 dB | 0.240 | +2.59 dB | **+12.39 dB** | 0.7528 | 0.673 |

---

### Extreme Interference Stress Test — `ResUNet2DPro` (`base_channels=64`, Dec 28 `20:25` snapshot, 120 samples)

Measured from `checkpoints/stress_test_resunet2d_pro.json` **prior to** the Dec 29 `10:30` checkpoint update (re-run after current training completes):

| Scenario | Raw SNR | DSP ΔSNR | DL SNR | DL ΔSNR | DL RMSE | DL r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extreme AWGN (−6 dB) | −5.98 dB | +0.73 dB | +5.87 dB | **+11.86 dB** | 0.5297 | 0.830 |
| In-band Fan Clutter | +3.40 dB | −3.65 dB | +8.68 dB | **+5.28 dB** | 0.3749 | 0.925 |
| AGC Step + 12 Bursts | −2.26 dB | +0.52 dB | +10.43 dB | **+12.69 dB** | 0.3036 | 0.954 |
| 25% Packet Dropout | +6.45 dB | −5.89 dB | +8.75 dB | **+2.30 dB** | 0.3736 | 0.925 |
| 2-Person Overlap | +1.39 dB | −2.30 dB | +3.77 dB | **+2.38 dB** | 0.6518 | 0.779 |
| **FULL HELL MODE** | −9.80 dB | +1.01 dB | +2.48 dB | **+12.28 dB** | 0.7628 | 0.664 |

---

### Tier-2 "Hard Hell" Stress Test — `ResUNet2DPro` (`checkpoints/stress_test_resunet2d_pro_hard_hell.json`, 120 samples)

Measured on the Dec 29 `10:30` checkpoint **before** adding clean pass-through, dead subcarriers, chirp jammers, and ADC clipping to `--hard-aug`:

| Scenario | Raw SNR | DSP ΔSNR | DSP r | DL SNR | DL ΔSNR | DL RMSE | DL r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Pass-Through | +120.00 dB | −117.80 dB | 0.667 | +11.19 dB | −108.81 dB | 0.2952 | 0.951 |
| 30% Dead Subcarriers | +3.36 dB | −2.68 dB | 0.509 | +4.78 dB | **+1.43 dB** | 0.5877 | 0.808 |
| BLE Chirp Jammer | +1.70 dB | −2.30 dB | 0.523 | +5.81 dB | **+4.12 dB** | 0.5173 | 0.856 |
| 50% Packet Dropout | +3.09 dB | −3.59 dB | 0.334 | +4.86 dB | **+1.77 dB** | 0.5752 | 0.817 |
| ADC Saturation Clip | +3.14 dB | −2.67 dB | 0.522 | +1.10 dB | −2.04 dB | 0.8881 | 0.452 |
| 3-Person Crowd | +0.22 dB | −1.81 dB | 0.476 | +3.63 dB | **+3.41 dB** | 0.6626 | 0.764 |
| **ULTRA HELL MODE** | **−11.05 dB** | **+1.33 dB** | **0.126** | **+0.24 dB** | **+11.29 dB** | **0.9765** | **0.408** |

---

## Final 13-Scenario Stress Test — `ResUNet2DPro Hard-Hell` (`csi_2d_pro_hardhell_best.pt`, 120 samples)

Fine-tuned 15 epochs from `csi_2d_pro_best.pt` with `--hard-aug` (12% clean pass-through, dead subcarriers, BLE chirp jammers, ADC clipping, 5%–45% dropout), `--widar-max 4000`, `--corr-weight 0.25`, `--grad-weight 0.10`:
- Validation loss dropped **`0.7302 → 0.4352`** (Epoch 14 best, **−40.4%**; `train=0.4203`).
- `unified_csi` validation benchmark: Raw `RMSE=1.1892` (`Corr=0.5620`, mean SNR `+14.90 dB` skewed by 12% clean `+120 dB` samples) | DSP `SNR=−2.01 dB` (`RMSE=1.3406`, `Corr=0.3957`) | **`resunet2d_pro` `SNR=+10.16 dB` (`RMSE=0.4949`, `Corr=0.8248`)**.

| Scenario | Raw SNR | DSP ΔSNR | DSP r | DL SNR | DL ΔSNR | DL RMSE | DL r | vs. Old Pro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extreme AWGN (−6 dB) | −5.98 dB | +0.72 dB | 0.325 | +5.96 dB | **+11.94 dB** | 0.5259 | 0.831 | +0.08 dB |
| In-band Fan Clutter | +3.40 dB | −3.65 dB | 0.543 | +9.26 dB | **+5.85 dB** | 0.3524 | 0.933 | **+0.57 dB** |
| AGC Step + 12 Bursts | −2.26 dB | +0.52 dB | 0.618 | +9.05 dB | **+11.31 dB** | 0.3641 | 0.946 | −1.38 dB |
| 25% Packet Dropout | +6.45 dB | −5.88 dB | 0.484 | +8.39 dB | **+1.94 dB** | 0.3874 | 0.919 | −0.36 dB |
| 2-Person Overlap | +1.39 dB | −2.30 dB | 0.509 | +3.92 dB | **+2.53 dB** | 0.6400 | 0.787 | +0.15 dB |
| **FULL HELL MODE** | −9.80 dB | +1.01 dB | 0.240 | +2.68 dB | **+12.47 dB** | 0.7454 | 0.674 | +0.19 dB |
| **Clean Pass-Through** | +120.00 dB | −117.80 dB | 0.667 | **+39.47 dB** | −80.53 dB | **0.0122** | **1.000** | **+28.28 dB** |
| 30% Dead Subcarriers | +3.32 dB | −2.64 dB | 0.507 | +5.44 dB | **+2.13 dB** | 0.5449 | 0.832 | **+0.70 dB** |
| BLE Chirp Jammer | +1.68 dB | −2.24 dB | 0.527 | +7.53 dB | **+5.84 dB** | 0.4328 | 0.894 | **+1.72 dB** |
| 50% Packet Dropout | +3.10 dB | −3.61 dB | 0.334 | +4.27 dB | **+1.17 dB** | 0.6140 | 0.791 | −0.60 dB |
| **ADC Saturation Clip** | +3.17 dB | −2.65 dB | 0.525 | **+5.81 dB** | **+2.64 dB** | **0.5174** | **0.853** | **+4.68 dB** |
| 3-Person Crowd | +0.23 dB | −1.82 dB | 0.476 | +3.68 dB | **+3.45 dB** | 0.6589 | 0.768 | +0.04 dB |
| **ULTRA HELL MODE** | **−11.09 dB** | **+1.33 dB** | **0.123** | **+0.65 dB** | **+11.74 dB** | **0.9324** | **0.442** | **+0.45 dB** |

---

## Stage-3 Polish 13-Scenario Stress Test — `ResUNet2DPro Stage 3` (`csi_2d_pro_stage3_best.pt`, NEW BEST)

Polished 8 epochs from `csi_2d_pro_hardhell_best.pt` with **zero `Widardata`** (real CSI only + synthetic), 3-person crowd overlap (`15%`), `--mask-loss-weight 2.0`, `--ema-decay 0.999`, `--grad-clip 1.0`, `lr=1e-4`:
- Monotonic EMA validation loss every epoch: **`0.5443 → 0.5392`** (Epochs `01/08` through `08/08` all saved).
- `unified_csi` validation benchmark: Raw `SNR=+14.85 dB` (`RMSE=1.1968`, `Corr=0.5618`) | DSP `SNR=−2.07 dB` (`RMSE=1.3493`, `Corr=0.3949`) | **`resunet2d_pro` `SNR=+10.34 dB` (`RMSE=0.4958`, `Corr=0.8238`)**.
- **Beats `csi_2d_pro_hardhell_best.pt` on 11 of 13 scenarios** — new flagship checkpoint to share and deploy (`--arch resunet2d_pro --base-channels 64`).

| Scenario | Raw SNR | DSP ΔSNR | DSP r | DL SNR | DL ΔSNR | DL RMSE | DL r | vs. Stage 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extreme AWGN (−6 dB) | −5.98 dB | +0.72 dB | 0.325 | +5.97 dB | **+11.95 dB** | 0.5254 | 0.831 | +0.01 dB |
| In-band Fan Clutter | +3.40 dB | −3.65 dB | 0.543 | +9.26 dB | **+5.86 dB** | 0.3521 | 0.933 | +0.01 dB |
| AGC Step + 12 Bursts | −2.26 dB | +0.52 dB | 0.618 | +8.89 dB | **+11.15 dB** | 0.3689 | 0.942 | −0.16 dB |
| 25% Packet Dropout | +6.45 dB | −5.88 dB | 0.484 | +8.47 dB | **+2.02 dB** | 0.3841 | 0.920 | **+0.08 dB** |
| 2-Person Overlap | +1.39 dB | −2.30 dB | 0.509 | +3.97 dB | **+2.58 dB** | 0.6367 | 0.787 | **+0.05 dB** |
| **FULL HELL MODE** | −9.80 dB | +1.01 dB | 0.240 | +2.69 dB | **+12.49 dB** | 0.7439 | 0.674 | +0.02 dB |
| **Clean Pass-Through** | +120.00 dB | −117.80 dB | 0.667 | **+40.93 dB** | −79.07 dB | **0.0103** | **1.000** | **+1.46 dB** |
| 30% Dead Subcarriers | +3.32 dB | −2.64 dB | 0.507 | +5.49 dB | **+2.17 dB** | 0.5421 | 0.834 | **+0.05 dB** |
| BLE Chirp Jammer | +1.68 dB | −2.24 dB | 0.527 | +7.59 dB | **+5.91 dB** | 0.4295 | 0.896 | **+0.07 dB** |
| 50% Packet Dropout | +3.10 dB | −3.61 dB | 0.334 | +4.33 dB | **+1.23 dB** | 0.6096 | 0.794 | **+0.06 dB** |
| **ADC Saturation Clip** | +3.17 dB | −2.65 dB | 0.525 | **+5.93 dB** | **+2.76 dB** | **0.5097** | **0.858** | **+0.12 dB** |
| 3-Person Crowd | +0.23 dB | −1.82 dB | 0.476 | +3.73 dB | **+3.50 dB** | 0.6552 | 0.769 | **+0.05 dB** |
| **ULTRA HELL MODE** | −11.09 dB | +1.33 dB | 0.123 | +0.61 dB | **+11.70 dB** | 0.9367 | 0.435 | −0.04 dB |

---

## Research Paper Discussion: Why Deep 2D Residual Denoising Outperforms Classical & High-End Filters

Conventional signal filters—ranging from standard designs (Butterworth/bandpass, moving average, median, Savitzky–Golay) to advanced model-based estimators (Kalman, Wiener, wavelet thresholding, adaptive LMS)—rely on fixed structural assumptions: that interference occupies a separate frequency band from the signal of interest, follows stationary Gaussian statistics, and arrives without missing observations. Real-world Wi-Fi Channel State Information (CSI) routinely violates all three assumptions simultaneously.

| Interference Regime | Normal / High-End Classical Filters | Proposed `ResUNet2D` / `ResUNet2DPro` | Verified Evidence (`UT-HAR`, 60 samples, `v2`) |
| --- | --- | --- | --- |
| **In-band clutter (1–2 Hz fan / AC)** | Overlaps human breathing/walking band; bandpass and wavelet filters either retain the clutter or attenuate the target. | Exploits joint **2D time–subcarrier geometry** (`90 × 256`) to separate structured motion from narrow-spatial-mode clutter. | DSP: `−3.62 dB` (`r=0.534`) vs. DL: **`+6.25 dB` ΔSNR** (`+9.67 dB` out, `r=0.940`) |
| **Packet dropout bursts (25%)** | Zero-valued gaps smear across neighboring samples during filtering, distorting envelope and phase trends. | Detects sharp dropout edges via gradient channels (`∂x/∂t`, `∂x/∂c`) and **inpaints** missing frames in context. | DSP: `−5.96 dB` (`r=0.459`) vs. DL: **`+3.36 dB` ΔSNR** (`+9.80 dB` out, `r=0.939`) |
| **AGC steps & impulse bursts** | Non-additive, non-Gaussian discontinuities violate Wiener/Kalman linearity and stationarity assumptions. | Learns non-linear residual noise subtraction (`x − pred_noise`) to remove gain steps and spikes without smearing. | DSP: `+0.86 dB` (`r=0.617`) vs. DL: **`+13.16 dB` ΔSNR** (`+10.99 dB` out, `r=0.964`) |
| **Extreme broadband noise (−6 dB)** | Heavy low-pass smoothing suppresses high-frequency noise at the cost of lagging or erasing real motion peaks. | Attention-assisted encoder–decoder aggregates context across the full 2.5 s window to preserve motion structure. | DSP: `+0.74 dB` (`r=0.313`) vs. DL: **`+12.51 dB` ΔSNR** (`+6.52 dB` out, `r=0.850`) |
| **Stacked multi-fault corruption** | Chaining multiple DSP stages (outlier removal → interpolation → detrend → bandpass) compounds errors across steps. | Jointly resolves overlapping people, fan clutter, AGC jumps, packet drops, and AWGN in a **single forward pass**. | DSP: `+1.04 dB` (`r=0.227`) vs. DL: **`+12.49 dB` ΔSNR** (`+2.74 dB` out, `r=0.691`) |

### Key Trade-Offs & Limitations (Honest Scope)
- **Zero-data guarantee:** Classical filters require no training data and exhibit provable linear/time-invariant behavior on unseen distributions.
- **Compute footprint:** IIR/FIR and lightweight Kalman filters execute in microseconds on microcontrollers; `ResUNet2DPro` (`55.45 MB`) targets GPU or edge-accelerator inference.
- **Clean-signal fidelity:** Adding 12% clean identity pass-through samples eliminated the over-smoothing risk (`Clean Pass-Through` improved from `+11.19 dB`, `RMSE=0.2952` to **`+39.47 dB`, `RMSE=0.0122`, `r=1.000`**).

---

## Pending Work
- Run `src/eval_csi.py` per dataset on `csi_2d_pro_hardhell_best.pt` (`UT-HAR`, `NTU-Fi_HAR`, `NTU-Fi-HumanID`, `Widardata`, `Synthetic`).
- Re-run `src/stress_test_csi.py --suite all --num-samples 120` on `csi_unified_2d_hard_best.pt` (`v2`) for a full 13-scenario comparison against `ResUNet2DPro Hard-Hell`.
- Regenerate `wifi-csi-math-monograph.pdf` if updated final charts are needed for the paper submission.
