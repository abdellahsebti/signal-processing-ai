# Datasets & Storage Sizing

## Multi-Domain Public Datasets

| Domain | Dataset | Format / Size | Primary Use | Official Source |
| --- | --- | --- | --- | --- |
| **Biomedical (ECG)** | MIT-BIH Arrhythmia (`mitdb` v1.0.0) | WFDB / ~73.5 MB ZIP | Clean 360 Hz two-channel ECG waveforms (48 half-hour records) | [PhysioNet MIT-BIH](https://www.physionet.org/physiobank/database/mitdb/) |
| **Biomedical Noise** | MIT-BIH Noise Stress Test (`nstdb` v1.0.0) | WFDB / ~67.7 MB ZIP | Real baseline wander, muscle artifact, and electrode motion noise (ODC-By 1.0) | [PhysioNet NSTDB](https://physionet.org/content/nstdb/) |
| **Speech / Audio** | VoiceBank + DEMAND | 16 kHz / 48 kHz (CC BY 4.0) | Paired clean/noisy speech denoising (11,572 train, 824–872 test utterances) | [Edinburgh DataShare](https://doi.org/10.7488/ds/2117) / Hugging Face (`JacobLinCool/VoiceBank-DEMAND-16k`) |
| **Vibration / Industrial** | CWRU Bearing Data Center | MATLAB `.mat` (12 kHz & 48 kHz) | Normal & faulty motor bearing vibration filtering | [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file) |
| **RF / Wireless** | DeepSig RadioML 2018.01A | HDF5 (2M × 1,024 complex I/Q) | Complex signal filtering & modulation classification (CC BY-NC-SA 4.0) | [DeepSig Datasets](https://www.deepsig.ai/datasets/) |
| **Synthetic (Custom)** | `scripts/generate_synthetic.py` | Compressed `.npz` | Multi-tone, chirp, AM/FM, pulse train, ECG-like waves with controlled noise | Generated locally |

## Local Snapshot (at time of writing)

- `data/raw/mitdb.zip` (~77 MB) and `data/raw/mitdb/` — **present**.
- `data/raw/nstdb.zip` — **0 bytes** (incomplete/pending; remove or re-run download if stuck).
- `data/raw/voicebank/` — folder exists (check whether Hugging Face cache download finished).
- `data/synthetic/synthetic_signals.npz` — **0 bytes** (incomplete/in progress).

## Synthetic Dataset Sizing Math

In `scripts/generate_synthetic.py`, each pair (`clean` + `noisy`) at `--length 2048` in `float32` occupies:
`2 × 2,048 × 4 bytes = 16,384 bytes (16 KB)` uncompressed.

| `--samples` | Uncompressed (`clean` + `noisy`) | Recommended PC RAM | Notes |
| --- | --- | --- | --- |
| `5,000` | ~82 MB | Any | Fast debugging & fixed benchmark set |
| `20,000` | ~328 MB | 4 GB+ | Compact fixed train/val split |
| `50,000` | ~819 MB | 8 GB+ | Large fixed benchmark set |
| `100,000` | ~1.64 GB | 8–16 GB | Safe upper bound on 8 GB systems |
| `250,000` | ~4.10 GB | 16 GB+ | Heavy single `.npz` file |
| `500,000` | ~8.19 GB | 32 GB+ | Slow to compress & load |
| `5,000,000` | ~81.92 GB | Not practical | Will OOM on desktop PCs |

Because the script allocates the full arrays in RAM before compressing with `np.savez_compressed`, keep uncompressed size well under half of total RAM.

## Best Practice for Massive Training Sets (5M+ Samples)

Do **not** save 5,000,000 synthetic pairs to disk. Instead:
1. Keep a small fixed `.npz` validation/test set (e.g., `5,000` pairs) for apples-to-apples comparisons against classical DSP filters.
2. Generate training signals **on the fly** inside a PyTorch `Dataset` / `IterableDataset` with `DataLoader(..., num_workers=...)` — **0 GB** on disk, minimal RAM, and brand-new random noise realizations every epoch.
