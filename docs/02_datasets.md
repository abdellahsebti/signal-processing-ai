# Datasets Status & Strategy (Through-Wall Wi-Fi CSI)

## 1. Extracted Real Wi-Fi CSI Datasets (`data/raw/csi/`)

All four SenseFi benchmark archives have been downloaded and extracted locally:

| Dataset | Folder | Format / Key | Tensor Shape | Status |
| --- | --- | --- | --- | --- |
| **UT-HAR** | `data/raw/csi/UT_HAR/` | `.npy` stored as `.csv` (`X_train`, `X_val`, `X_test`) | `(90, 250)` after transpose | Extracted & trained |
| **NTU-Fi HAR** | `data/raw/csi/NTU-Fi_HAR/` | `.mat` (`CSIamp` / `CSIphase`) | `(3, 114, 500)` (`::4` from 2000) | Extracted |
| **NTU-Fi HumanID** | `data/raw/csi/NTU-Fi-HumanID/` | `.mat` (`CSIamp` / `CSIphase`) | `(3, 114, 500)` | Extracted |
| **Widar** | `data/raw/csi/Widardata/` | `.csv` | BVP `(22, 20, 20)` | Extracted |

Supporting cloned repos in `data/raw/csi/`:
- `sensefi_repo/` — official `WiFi-CSI-Sensing-Benchmark` reference code & README.
- `esp32_har_breathing/` — `Embedded_WiFi_Sensing` (ESP32 HAR + breathing CSI).

Original ZIP archives remain in `data/raw/csi/Data/`:
- `UT_HAR.zip` (~383 MB)
- `Widardata.zip` (~1.14 GB)
- `NTU-Fi-HumanID.zip` (~2.82 GB)
- `NTU-Fi_HAR.zip` (~4.74 GB)

## 2. On-the-Fly Synthetic Wi-Fi CSI Simulator

Implemented in `src/datasets/synthetic_csi.py` (`SyntheticCSIDataset`):
- Simulates multi-subcarrier CSI (`C × T`, default `30 × 256`) with breathing (`0.15–0.45 Hz`), walking/gesture Doppler, strong static wall multipath clutter, slow drift, AGC burst spikes, and broadband thermal noise (`−10 dB` to `+15 dB`).
- Uses **0 GB disk space** and generates unique pairs dynamically.

## 3. Auxiliary Non-CSI Datasets (Already on Disk)

Kept only as optional generic 1D denoising references:
- `data/synthetic/synthetic_signals.npz` (~3.55 GB)
- `data/raw/mitdb/` & `data/raw/mitdb.zip` (~77 MB, ECG)
- `data/raw/nstdb.zip` (~61.9 MB, ECG noise)
