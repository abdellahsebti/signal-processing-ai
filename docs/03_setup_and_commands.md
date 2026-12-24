# Setup & Command Reference (Windows)

## 1. Create & Activate `.venv`

**PowerShell:**
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

**Command Prompt (CMD):**
```cmd
py -3 -m venv .venv
.venv\Scripts\activate.bat
```

Or run the bundled helper script to create `.venv`, upgrade `pip`, and install dependencies in one step:
```powershell
.\setup_venv.ps1
```

## 2. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Generate Synthetic Signals

```powershell
# Fast default (5,000 pairs, ~82 MB uncompressed)
python scripts/generate_synthetic.py --samples 5000 --length 2048 --fs 500

# Larger fixed set (e.g., 50,000 pairs, ~819 MB uncompressed)
python scripts/generate_synthetic.py --samples 50000 --length 2048 --fs 500
```

Flags:
- `--samples`: number of `(noisy, clean)` pairs
- `--length`: window length in samples (default `2048`)
- `--fs`: sampling frequency in Hz (default `500.0`)
- `--seed`: RNG seed (default `42`)
- `--out`: output `.npz` path (default `data/synthetic/synthetic_signals.npz`)

## 4. Download Public Real-World Datasets

```powershell
# Download MIT-BIH Arrhythmia + NSTDB real noise + CWRU vibration
python scripts/download_data.py --datasets mitdb nstdb cwru

# Optional: VoiceBank+DEMAND 16 kHz speech via Hugging Face
python scripts/download_data.py --datasets voicebank

# Everything supported by the script
python scripts/download_data.py --datasets all
```

If an earlier download left a `0`-byte file (for example `data/raw/nstdb.zip`), delete that empty file before re-running `download_data.py` so the script doesn't skip it.

For **DeepSig RadioML 2018.01A** (~20 GB HDF5), download manually from [DeepSig Datasets](https://www.deepsig.ai/datasets/) or via Kaggle (`kaggle datasets download -d pinxau1000/radioml2018`) into `data/raw/radioml/`.

## 5. Check Your PC RAM & Free Disk Space

```powershell
$os = Get-CimInstance Win32_OperatingSystem
$d = Get-PSDrive C
"RAM Total: $([math]::Round($os.TotalVisibleMemorySize/1MB,1)) GB | Free C: $([math]::Round($d.Free/1GB,1)) GB"
```
