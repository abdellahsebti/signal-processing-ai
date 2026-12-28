# Experiment Results & Checkpoints Log

## Saved Checkpoints (`checkpoints/`)

| File | Size | Architecture | Task |
| --- | ---: | --- | --- |
| `resunet1d_best.pt` | 7.5 MB | `ResUNet1D` (`C=1`, `base=32`, 1,955,841 params) | Generic 1D synthetic denoising |
| `csi_real_ut_har_best.pt` | 17.0 MB | `ResUNet1D` (`C=90`) | Real UT-HAR Wi-Fi CSI denoising |
| `csi_real_ntu_fi_best.pt` | 17.3 MB | `ResUNet1D` (`C=342`) | Real NTU-Fi Wi-Fi CSI denoising |
| `csi_unified_csi_best.pt` | 66.3 MB | `ResUNet1DPro` (`90 × 256`) | Unified cross-hardware CSI (80 ep, best ep 78) |
| `csi_unified_2d_best.pt` | 11.9 MB | `ResUNet2D` (`90 × 256`, 3,109,025 params) | Unified CSI + Widar BVP (in progress, last logged ep 35/60) |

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

## Pending Evaluation
- Run `src/eval_csi.py` on `csi_unified_csi_best.pt` and `csi_unified_2d_best.pt` (per-dataset scores).
- Run `src/stress_test_csi.py` (6 extreme interference scenarios + MP4 reel).
- Record and paste the resulting JSON/table metrics into this file.
