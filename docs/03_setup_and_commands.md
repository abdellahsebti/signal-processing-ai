# Setup, Training, Evaluation & Demo Commands (Windows)

## 1. Environment & CUDA (Verified)

Detected GPU: **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**

```powershell
# Activate .venv
.\.venv\Scripts\Activate.ps1

# Verify CUDA is active
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

# One-time install for H.264 MP4 animation export
pip install imageio-ffmpeg
```

## 2. Training Commands

### A. Upgraded `ResUNet2DPro` (`base_channels=64`, flagship `csi_2d_pro_hardhell_best.pt`)
```powershell
# Stage 1 — Train from scratch (faster real-CSI focus; optional --mask-channel --noise-gate)
python -m src.train_csi --mode unified_csi --arch resunet2d_pro --base-channels 64 --widar-max 2000 --synthetic-mix 4000 --lr 1e-3 --epochs 25 --batch-size 16 --require-cuda --out checkpoints\csi_2d_pro_stage1.pt

# Stage 2 — Hard-Hell + Clean Pass-Through fine-tune (flagship checkpoint)
python -m src.train_csi --mode unified_csi --arch resunet2d_pro --base-channels 64 --resume checkpoints\csi_2d_pro_best.pt --out checkpoints\csi_2d_pro_hardhell_best.pt --hard-aug --widar-max 4000 --corr-weight 0.25 --grad-weight 0.10 --lr 3e-4 --batch-size 32 --epochs 15 --require-cuda

# Stage 3 — Real-CSI only polish (drops Widardata, adds EMA + grad clip + mask-weighted loss)
python -m src.train_csi --mode unified_csi --arch resunet2d_pro --base-channels 64 --resume checkpoints\csi_2d_pro_hardhell_best.pt --out checkpoints\csi_2d_pro_stage3_best.pt --widar-train --widar-val --hard-aug --corr-weight 0.25 --grad-weight 0.10 --mask-loss-weight 2.0 --ema-decay 0.999 --grad-clip 1.0 --lr 1e-4 --batch-size 32 --epochs 8 --require-cuda

# Full 13-scenario stress test on ResUNet2DPro (must match --base-channels 64)
python -m src.stress_test_csi --checkpoint checkpoints\csi_2d_pro_hardhell_best.pt --arch resunet2d_pro --base-channels 64 --suite all --num-samples 120
```

### B. Unified Cross-Hardware `ResUNet2D` (`base_channels=32`, 3.11M params)
```powershell
python -m src.train_csi --mode unified_csi --arch resunet2d --base-channels 32 --epochs 60 --batch-size 32 --require-cuda --out checkpoints\csi_unified_2d_best.pt
# Fine-tune with --hard-aug:
python -m src.train_csi --mode unified_csi --arch resunet2d --base-channels 32 --resume checkpoints\csi_unified_2d_best.pt --out checkpoints\csi_unified_2d_hard_best.pt --widar-max 0 --synthetic-mix 4000 --hard-aug --lr 3e-4 --epochs 15 --batch-size 32 --require-cuda
```

### C. Unified Cross-Hardware `ResUNet1DPro`
```powershell
python -m src.train_csi --mode unified_csi --arch resunet1d_pro --epochs 80 --batch-size 32 --require-cuda --out checkpoints\csi_unified_csi_best.pt
```

### D. Single-Dataset Runs & Sanity Checks
```powershell
# Real UT-HAR
python -m src.train_csi --mode real_ut_har --ut-har-train data/raw/csi/UT_HAR/data/X_train.csv --ut-har-val data/raw/csi/UT_HAR/data/X_val.csv --epochs 50 --batch-size 64 --require-cuda

# Combined NTU-Fi (342 channels)
python -m src.train_csi --mode real_ntu_fi --epochs 30 --batch-size 32 --require-cuda

# Synthetic CSI (0 GB disk)
python -m src.train_csi --mode synthetic_csi --subcarriers 30 --time-len 256 --train-samples 20000 --val-samples 2000 --epochs 20 --batch-size 64 --require-cuda
```

## 3. Evaluation & Per-Dataset Benchmarking

Score each dataset separately (no `Widardata` dilution) against the classical DSP baseline:
```powershell
python -m src.eval_csi --checkpoint checkpoints\csi_2d_pro_hardhell_best.pt --arch resunet2d_pro --base-channels 64 --max-samples 250 --out checkpoints\eval_2d_pro_hardhell.json
python -m src.eval_csi --checkpoint checkpoints\csi_unified_2d_hard_best.pt --arch resunet2d --base-channels 32 --max-samples 250 --out checkpoints\eval_2d_hard.json
```
*(Add `--skip-dsp` for a fast model-only run.)*

## 4. Extreme Interference Stress Test (JSON + PNG + Live MP4 Reel)

Use `--suite standard` (6 original scenarios), `--suite hard_hell` (`Clean Pass-Through` + 6 Tier-2 brutal scenarios), or `--suite all` (all 13 scenarios):
```powershell
python -m src.stress_test_csi --checkpoint checkpoints\csi_2d_pro_hardhell_best.pt --arch resunet2d_pro --base-channels 64 --suite all --num-samples 120
python -m src.stress_test_csi --checkpoint checkpoints\csi_unified_2d_hard_best.pt --arch resunet2d --base-channels 32 --suite all --num-samples 120
```
*(Flags: `--no-show` to skip auto-open, `--no-video` to skip MP4 rendering.)*

## 5. Visualizations & Concept MP4 Demo

```powershell
# Static 2D heatmaps + 2D FFT spectra + 3D surfaces on unseen UT-HAR
python -m src.visualize_2d --checkpoint checkpoints\csi_2d_pro_hardhell_best.pt --arch resunet2d_pro --sample-idx 0 --out checkpoints\before_after_2d_full.png

# Live packet-sweeping MP4 demo on real unseen UT-HAR CSI
python -m src.animate_csi --checkpoint checkpoints\csi_unified_2d_hard_best.pt --arch resunet2d --out checkpoints\csi_2d_demo.mp4
python -m src.animate_csi --checkpoint checkpoints\csi_unified_csi_best.pt --arch resunet1d_pro --out checkpoints\csi_1d_demo.mp4
```

## 6. Commit Progress

`.gitignore` excludes `.venv/`, `data/raw/`, and `data/synthetic/` (and tracks `checkpoints/`). Stage explicitly so stray OS folders (like `Microsoft/`) are not committed:
```powershell
git status
git add README.md docs/ src/ checkpoints/csi_2d_pro_hardhell_best.pt
git commit -m "Add Hard-Hell Pro model, 13-scenario stress tests, EMA/grad-clip/mask loss, stream helper, and updated docs"
```
