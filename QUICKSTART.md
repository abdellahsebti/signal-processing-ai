# Quick Start Guide — Through-Wall Wi-Fi CSI Denoiser

Use the latest flagship model (**`checkpoints/csi_2d_pro_stage3_best.pt`**, `ResUNet2DPro`, `base_channels=64`) to denoise real Wi-Fi CSI recordings in minutes.

---

## Option A: One-Command Interactive Setup (`setup_and_run.py`)

Run this single script — it asks whether you use **Windows** or **Linux**, clones the repo if needed, creates `.venv`, installs dependencies, explains accepted input files, and runs the denoiser:

```bash
python setup_and_run.py
```

---

## Option B: Manual Setup

### If you use **Windows (PowerShell)**
```powershell
git clone https://github.com/abdellahsebti/signal-processing-ai.git
cd signal-processing-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### If you use **Linux / macOS (Bash)**
```bash
git clone https://github.com/abdellahsebti/signal-processing-ai.git
cd signal-processing-ai
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(CUDA GPU is used automatically if available; CPU works out of the box.)*

---

## What Kind of File You Must Give

| Format | Requirement | Example Shape |
| --- | --- | --- |
| **`.npy`** | NumPy 2D amplitude array `(C, T)` or `(T, C)` | `(90, 256)`, `(30, 1000)`, `(250, 90)` |
| **`.csv`** | Comma-separated numbers (**no text headers**) | `90 rows × 256 cols` (or transposed) |
| **`.mat`** | MATLAB file with `CSIamp` (or first 2D/3D numeric array) | `(342, 500)` or `(3, 30, 500)` |

**Handled automatically by `src/denoise_csi.py`:**
- Auto-transposes `(T, C)` → `(C, T)` when rows look like time (`C ∈ {30, 56, 64, 90, 114, 342}`).
- Resamples any subcarrier count to `90`.
- Removes per-subcarrier DC offset and normalizes to unit standard deviation.
- Replaces `NaN`/`Inf` with `0.0`.
- Handles **long captures (`> 256` packets)** using **50% overlapping Hann-window blending** (no seams).

---

## How to Run

```bash
# Basic (.npy, .csv, or .mat) -> saves <input>_denoised.npy
python -m src.denoise_csi --input path/to/my_csi.npy

# Save to a specific file + generate a before/after PNG plot
python -m src.denoise_csi --input path/to/my_csi.mat --output clean.npy --plot

# Force CPU and export as CSV
python -m src.denoise_csi --input path/to/my_csi.csv --output clean.csv --device cpu

# Multiply output back by input std (keeps original amplitude scale)
python -m src.denoise_csi --input path/to/my_csi.npy --output clean.npy --restore-scale
```

### Lightweight Checkpoint Option (Optional)
If you need a smaller/faster model (`11.89 MB` instead of `55.46 MB`), pass:
```bash
python -m src.denoise_csi --input my_csi.npy \
  --checkpoint checkpoints/csi_unified_2d_hard_best.pt \
  --arch resunet2d --base-channels 32 --plot
```

---

## Python API Usage

```python
from pathlib import Path
from src.denoise_csi import denoise_csi_file

clean = denoise_csi_file(
    input_path=Path("my_csi.npy"),
    output_path=Path("clean.npy"),
    checkpoint=Path("checkpoints/csi_2d_pro_stage3_best.pt"),
    arch="resunet2d_pro",
    base_channels=64,
    plot=True,
)
```
