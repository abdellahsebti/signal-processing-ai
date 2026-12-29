# Real-World Deployment Guide: Through-Wall Wi-Fi Sensing & Food Quality Control

This document outlines how to take the denoising models built in this repository (`ResUNet1D`, `ResUNet1DPro`, `ResUNet2D`, `ResUNet2DPro`) from offline benchmark datasets (`UT-HAR`, `NTU-Fi`, `Widardata`) into two real-world prototypes:
1. **Through-Wall Wi-Fi CSI Sensing** (presence, motion, falls, breathing)
2. **Non-Destructive Food Quality Control** (reusing the same signal-denoising backbone)

---

## Track A — Through-Wall Wi-Fi CSI Sensing

### 1. Hardware Reality Check
Standard consumer USB Wi-Fi adapters on Windows (including typical 2.4 GHz dongles) generally **do not expose raw OFDM Channel State Information (CSI)** to user-space drivers—they usually only expose **RSSI** (a single power scalar per packet).

To capture real multi-subcarrier CSI matrices for inference, use one of these supported hardware paths:

| Hardware Option | CSI Tool / Firmware | Approx. Subcarriers | Best Use Case |
| --- | --- | ---: | --- |
| **ESP32 / ESP32-S3** (2 boards: TX + RX, or router + RX) | Espressif `esp-csi` | 52–64 (HT20) / 114 (HT40) | Cheapest, fastest path for live Serial/UDP streaming into Python |
| **Raspberry Pi + Nexmon** (supported Broadcom chip) | `nexmon_csi` | 64–256 | Standalone Linux receiver |
| **Intel 5300 NIC** (Linux) | `linux-80211n-csitool` | 30 × 3 antennas (`90`) | Matches `UT-HAR` format directly |
| **Atheros AR93xx/95xx NIC** (Linux) | `Atheros-CSI-Tool` | 114 × 3 antennas (`342`) | Matches `NTU-Fi` format directly |

### 2. End-to-End Live Pipeline

```text
CSI Hardware Stream (Serial / UDP / pcap)
  └─> Packet Parser (extract I/Q -> amplitude & sanitized phase)
        └─> Sliding Ring Buffer (resample/resize to 90 x 256)
              └─> Preprocessing (per-subcarrier DC removal + unit-std scaling)
                    └─> Denoiser (ResUNet2D / ResUNet2DPro on CUDA/CPU)
                          └─> Downstream Head:
                                • Presence / motion energy threshold
                                • Breathing rate (0.15–0.45 Hz FFT peak)
                                • Activity classifier (UT-HAR classes)
```

### 3. Live Data Collection & Calibration Protocol
To make the model generalize to your real walls and rooms:
1. **Empty-room baseline (2–5 min):** capture with no person behind the wall to record static multipath clutter, fan/AC interference, and noise floor.
2. **Controlled motion captures:** record distinct actions (`empty`, `standing`, `walking`, `breathing`, `fall`) behind:
   - Line-of-sight (no wall)
   - Thin interior partition (drywall/wood)
   - Concrete/brick wall
3. **Train/test split rule:** always hold out an **entire recording session or different room/person** as your test set so scores reflect true generalization.
4. **Fine-tune on real noise:** mix a small set of real captured windows into Stage 2 fine-tuning (or calibrate a lightweight downstream classifier on top of the frozen denoiser).

### 4. Practical Rollout Milestones
- **Step 1 (Hardware link):** Stream live ESP32 CSI packets over UDP/Serial into a Python ring buffer and plot real-time heatmaps.
- **Step 2 (Latency check):** Measure inference time per `(90, 256)` window on your RTX 4060 (target `< 50 ms` for smooth 10–20 Hz rolling updates).
- **Step 3 (Downstream task):** Start with **motion/presence detection**, then add **activity classification** or **breathing rate estimation**.
- **Step 4 (Privacy & safety):** Test only in spaces you own or have explicit consent to monitor.

---

## Track B — Food Quality Control (Non-Destructive Sensing)

### 1. Honest Physics Check
Commodity **2.4 GHz Wi-Fi** has a wavelength of **`~12.5 cm`** (`~6 cm` at 5 GHz). That is ideal for detecting human bodies and motion through walls, **not** tiny bruises, surface mold, or fine chemical spoilage inside a single piece of fruit.

For **Wi-Fi / RF sensing** to work reliably in food QC, the physical setup must target **large-scale dielectric/moisture shifts** (for example: bulk grain moisture, crate-level ripeness, or liquid-content changes inside a fixed, shielded test chamber with fixed antenna geometry).

### 2. Sensor Paths That Reuse This Exact Repo
Your `ResUNet1D` / `ResUNet2D` denoising architecture works on **any** noisy `(channels, time)` matrix. Pairing it with the right sensor gives much stronger real-world accuracy than bare 2.4 GHz Wi-Fi:

| Sensing Modality | What It Detects Best | Tensor Shape `(C, T)` | Role of This Repo |
| --- | --- | --- | --- |
| **Acoustic / Ultrasonic echo** | Internal cracks, hollowness, crispness, firmness | `(1–8, 256–2048)` or STFT `(F, T)` | Strip factory vibration & echo clutter |
| **NIR / Spectral sensor** (`AS7262`/`AS7263`/`AS7265x`) | Ripeness, moisture, sugar/browning shifts | `(6–18, T)` | Denoise ambient light flicker & drift |
| **Gas / E-nose array** (`BME688`, MQ-series) | Spoilage gases, fermentation, freshness decay | `(4–16, T)` | Remove baseline drift, humidity spikes, sensor noise |
| **Controlled RF / UWB / mmWave** | Bulk moisture & internal density variation | `(C, T)` | Remove multipath, clutter, and low-SNR noise |

### 3. Prototype Architecture for Food QC

```text
Controlled Test Fixture (fixed distance, lighting/shielding)
  └─> Sensor Capture (Acoustic / Spectral / Gas / RF)
        └─> Preprocessing (mean subtraction, normalization, windowing)
              └─> ResUNet Denoiser (clean away drift, vibration, bursts)
                    └─> Quality Head:
                          • Classification: Fresh / Ripe / Defective / Spoiled
                          • Regression: moisture %, firmness score, shelf-life days
```

### 4. Dataset & Validation Checklist
1. **Define clear ground-truth labels** before collecting (e.g., storage day count, moisture meter reading, Brix/firmness measurement, or visual grading).
2. **Control confounders:** keep ambient temperature, humidity, and sample placement consistent—or record them as extra channels.
3. **Avoid batch leakage:** split train/val/test by **separate food items or batches**, never random overlapping windows from the same apple/sample.
4. **Compare Raw vs. DSP vs. Denoised:** prove that denoising improves final **classification accuracy (F1)** or **regression error (MAE/RMSE)**—not just SNR.

---

## Detecting Normal vs. Abnormal Food

The `ResUNet` denoiser does **not** decide normal vs. abnormal by itself—it strips away drift, vibration, and noise so the physical difference stands out cleanly.

### 1. Three Proven ML Detection Patterns

| Approach | Data Needed | How It Decides | Best When |
| --- | --- | --- | --- |
| **1. Anomaly Detection (Autoencoder)** | **Only normal/fresh** food | Low reconstruction error = Normal; high error = Abnormal | You have many healthy samples and cannot collect every defect type |
| **2. Supervised Classification** | Labeled *Fresh / Ripe / Spoiled* | Denoised `(C, T)` or FFT features → CNN / XGBoost class probabilities | You have well-defined defect classes |
| **3. Regression (Quality Score)** | Continuous labels (*days old*, *moisture %*, *firmness*) | Flags abnormal when predicted score leaves the safe band | You want early warning before spoilage |

### 2. Calibration Rule
Measure anomaly scores on a **held-out validation batch of normal food** (never items seen in training) and set the initial cutoff at the **`95th percentile`** or **`mean + 3 × std`** of normal error. Verify recall and false-alarm rate on a separate abnormal batch.

### 3. Transfer-Learning Workflow for Food Waves
1. **Pick one target + one wave sensor** (acoustic/ultrasonic echo, NIR spectral, gas/E-nose, or controlled RF fixture).
2. **Collect 20–30+ separate items per class** (5–10 repeat scans each). Average 5–10 quiet scans per item to obtain a practical "clean" target wave; keep single noisy scans as inputs. Split strictly by **item/batch**.
3. **Match `(C, T)` & swap noise augmentations:** convert 1D acoustic echoes to STFT spectrograms for `ResUNet2DPro`, and inject real food-line artifacts (**50 Hz electrical hum**, **mechanical vibration**, **temperature/humidity drift**, and **contact dropouts**) when fine-tuning at low LR (`1e-4`, 10–20 epochs).
4. **Train the detection head on top:** freeze the denoiser, train the Autoencoder or Classifier, and report **unseen-batch F1 / accuracy** for Raw vs. Classical DSP vs. Denoised AI.

---

## Summary Recommendation
- **For Through-Wall Sensing:** Start with two **ESP32-S3** boards running `esp-csi` streaming into a Python UDP buffer feeding your trained `ResUNet2D` / `ResUNet2DPro`.
- **For Food Quality Control:** Reuse the **same denoising + classifier codebase**, swapping the input sensor to **ultrasonic/acoustic**, **NIR spectral**, or **gas array (E-nose)**—and reserve 2.4/5 GHz Wi-Fi CSI for controlled bulk-moisture or dielectric-shift fixtures.
