# Architecture & Project Design

## Core Idea

A modular **deep learning 1D signal processing & filtering pipeline** in PyTorch that takes raw, noisy waveforms, denoises/filters them, and benchmarks directly against classical DSP baselines (Butterworth bandpass, notch, Savitzky–Golay, wavelet thresholding).

The neural filter combines two complementary views:
- **Time-domain modeling** (1D Residual U-Net, Denoising Autoencoder, or TCN/BiGRU) to preserve sharp transients, peaks, and phase without ringing artifacts.
- **Time–frequency awareness** (Multi-Resolution STFT loss) so the model suppresses noise bands while preserving spectral energy instead of merely over-smoothing the waveform.

## End-to-End Pipeline

1. **Data & Noise Modeling**: Segment continuous signals into fixed overlapping windows, normalize (saving scale factors for exact reconstruction), and build paired `(noisy, clean)` examples across white Gaussian noise, 50/60 Hz powerline hum, baseline drift, electrode motion, muscle artifacts, and impulsive spikes.
2. **Classical DSP Baselines (`src/dsp/`)**: Implement standard Butterworth bandpass, notch, FIR/IIR, Savitzky–Golay, and wavelet thresholding filters to establish a quantitative baseline floor.
3. **Deep Learning Model (`src/models/`)**: Start with a **1D Residual U-Net** (multi-scale skip connections, fast convergence) and expand to TCN/BiGRU or spectral architectures as needed.
4. **Hybrid Loss (`src/losses/`)**: Combine time-domain reconstruction loss (L1/MSE), SNR loss, and Multi-Resolution STFT magnitude loss.
5. **Evaluation & Ablation (`src/metrics/`)**: Benchmark ΔSNR, RMSE, PRD (Percent Root-mean-square Difference), Pearson correlation, and inference latency across input SNR levels from −5 dB to +20 dB.
6. **Inference / Demo (`app/` & `scripts/infer.py`)**: Load a trained checkpoint, compare raw vs. classical DSP vs. DL output, and visualize waveform + FFT spectrum side by side.

## Target Directory Structure

```text
signal processing ai/
├── .venv/                   # Windows Python virtual environment
├── configs/                 # YAML configs (sampling rate, filter params, model, training)
├── data/
│   ├── raw/                 # Original downloaded datasets (never modified)
│   │   ├── mitdb/           # MIT-BIH Arrhythmia Database (ECG, 360 Hz)
│   │   ├── nstdb/           # MIT-BIH Noise Stress Test Database (real ECG noise)
│   │   ├── cwru/            # CWRU Bearing Vibration (.mat, 12 kHz / 48 kHz)
│   │   └── voicebank/       # VoiceBank+DEMAND 16 kHz speech denoising (optional)
│   ├── synthetic/           # Fixed synthetic validation/test pairs (.npz)
│   └── processed/           # Unified normalized windows for training
├── docs/                    # Project documentation
├── scripts/
│   ├── generate_synthetic.py # Generate paired synthetic (noisy, clean) signals
│   └── download_data.py      # Download MIT-BIH, NSTDB, CWRU, VoiceBank+DEMAND
├── src/                     # Planned core package
│   ├── dsp/                 # Classical baselines
│   ├── datasets/            # PyTorch Dataset loaders (including on-the-fly synthetic)
│   ├── models/              # 1D U-Net, Autoencoder, TCN/BiGRU
│   ├── losses/              # Hybrid Time + STFT + SNR loss
│   └── metrics/             # ΔSNR, RMSE, PRD, correlation
├── notebooks/               # EDA, spectrum plots, failure analysis
├── requirements.txt
├── setup_venv.ps1
└── README.md
```
