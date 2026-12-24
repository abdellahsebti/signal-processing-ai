# Signal Processing AI — Deep Learning Signal Filtering & Treatment

A modular PyTorch project for deep learning 1D signal denoising, filtering, and treatment across multiple domains (biomedical, vibration, audio, RF, and synthetic signals), benchmarked against classical DSP filters (Butterworth, Notch, Savitzky–Golay, Wavelet).

## Project Structure

```text
signal processing ai/
├── configs/                 # YAML configs (sampling rate, filter params, model, training)
├── data/
│   ├── raw/                 # Downloaded public datasets (never modified)
│   │   ├── mitdb/           # MIT-BIH Arrhythmia Database (ECG, 360 Hz)
│   │   ├── nstdb/           # MIT-BIH Noise Stress Test Database (real ECG noise)
│   │   ├── cwru/            # CWRU Bearing Vibration (.mat, 12 kHz / 48 kHz)
│   │   └── voicebank/       # VoiceBank+DEMAND 16kHz speech denoising (optional)
│   ├── synthetic/           # Generated paired (noisy, clean) signals (.npz)
│   └── processed/           # Unified normalized windows for training
├── scripts/
│   ├── generate_synthetic.py # Generate multi-type clean + corrupted signal pairs
│   └── download_data.py      # Download MIT-BIH, NSTDB, CWRU, and optional VoiceBank
├── src/
│   ├── dsp/                 # Classical baselines (Butterworth, Notch, Wavelet, FFT/STFT)
│   ├── datasets/            # PyTorch Dataset loaders & augmentations
│   ├── models/              # 1D U-Net, Denoising Autoencoder, TCN/BiGRU
│   ├── losses/              # Hybrid Time + Multi-Resolution STFT + SNR loss
│   └── metrics/             # ΔSNR, RMSE, PRD, Pearson correlation
├── notebooks/
├── requirements.txt
└── README.md
```

## Quick Start — Getting the Data

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Generate the synthetic paired dataset (instant ground truth for testing filters):
   ```bash
   python scripts/generate_synthetic.py --samples 5000 --length 2048 --fs 500
   ```

3. Download all freely accessible real-world datasets (MIT-BIH + NSTDB + CWRU):
   ```bash
   python scripts/download_data.py --datasets mitdb nstdb cwru
   ```

4. Optional large datasets:
   - **VoiceBank+DEMAND 16 kHz (speech, ~1.5 GB via Hugging Face):**
     ```bash
     python scripts/download_data.py --datasets voicebank
     ```
   - **DeepSig RadioML 2018.01A (RF complex I/Q, ~20 GB):**
     Download manually from [DeepSig Datasets](https://www.deepsig.ai/datasets/) or via Kaggle CLI (`kaggle datasets download -d pinxau1000/radioml2018`) into `data/raw/radioml/`.
