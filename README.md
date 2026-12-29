# Through-Wall Wi-Fi CSI Signal Filtering AI

A modular PyTorch project for filtering noisy **Wi-Fi Channel State Information (CSI)** coming from routers/NICs to isolate subtle human reflections through walls (presence, motion, walking, falls, and breathing).

Each CSI packet captures complex channel response across **antennas × OFDM subcarriers × time**. This project pairs **classical RF/CSI sanitization** with **deep learning denoising** (`ResUNet1D`, `ResUNet1DPro`, and `ResUNet2D`) to strip out wall-multipath clutter, slow drift, burst spikes, packet dropouts, and low-SNR thermal noise.

## Project Structure

```text
signal processing ai/
├── .venv/                       # Windows Python virtual environment
├── checkpoints/                 # Saved .pt weights, JSON sidecars, PNG plots, MP4 reels
├── data/
│   ├── raw/csi/                 # SenseFi (UT-HAR, NTU-Fi_HAR, NTU-Fi-HumanID), Widar 3.0
│   ├── synthetic/               # Auxiliary synthetic archive (gitignored)
│   └── processed/               # Optional preprocessed tensors (gitignored)
├── docs/
│   ├── 01_architecture.md       # Wi-Fi CSI pipeline, models (1D/2D/Pro), losses, metrics
│   ├── 02_datasets.md           # CSI dataset sources, local status, and sizing
│   ├── 03_setup_and_commands.md # Exact Windows commands (train, eval, stress test, MP4)
│   ├── 04_wifi_csi_through_wall.md # Domain deep dive on through-wall CSI challenges
│   ├── 05_results.md            # Verified checkpoints, 13-scenario benchmarks, paper discussion
│   ├── 06_math_behind_csi_filtering.md # Complete variable-by-variable mathematical monograph
│   └── 07_real_world_deployment_guide.md # Through-wall Wi-Fi CSI & food QC deployment guide
├── scripts/                     # Legacy/helper data scripts
├── src/
│   ├── datasets/                # UT-HAR, NTU-Fi, Widar 3.0, unified & synthetic CSI loaders
│   ├── dsp/                     # Clutter removal, Hampel, phase sanitization, Butterworth
│   ├── losses/                  # HybridSignalLoss (Time + STFT + Corr + 2D Grad + Mask L1)
│   ├── metrics/                 # SNR, ΔSNR, RMSE, PRD%, Pearson correlation
│   ├── models/                  # ResUNet1D, ResUNet1DPro, ResUNet2D, ResUNet2DPro
│   ├── train.py                 # Generic 1D synthetic sanity-check trainer
│   ├── train_csi.py             # Main CSI trainer (1D/2D/Pro, AMP, EMA, grad clip, sidecar JSON)
│   ├── eval_csi.py              # Per-dataset benchmark vs. classical DSP baseline
│   ├── infer_stream.py          # 50% overlapping Hann-window streaming inference helper
│   ├── stress_test_csi.py       # 13-scenario stress test (--suite standard|hard_hell|all)
│   ├── animate_csi.py           # Live packet-sweeping MP4 demo on real unseen CSI
│   ├── visualize_before_after.py # 1D/2D before-after comparison figure
│   └── visualize_2d.py          # True 2D heatmaps, 2D FFT spectra, and 3D surfaces
├── requirements.txt
├── setup_venv.ps1
└── README.md
```

## Documentation

- Start with [docs/03_setup_and_commands.md](docs/03_setup_and_commands.md) for training, evaluation, stress testing, and MP4 demo commands.
- See [docs/05_results.md](docs/05_results.md) for all verified checkpoints and experiment logs.
