"""Download public multi-domain 1D signal datasets into data/raw/."""

import argparse
from pathlib import Path
import zipfile
import requests
from tqdm import tqdm


RAW_DIR = Path("data/raw")

PHYSIONET_ZIPS = {
    "mitdb": "https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip",
    "nstdb": "https://physionet.org/static/published-projects/nstdb/mit-bih-noise-stress-test-database-1.0.0.zip",
}

# Small representative CWRU Drive-End 12 kHz MATLAB files (Normal + Ball/Inner/Outer faults)
CWRU_FILES = {
    "Normal_0hp_97.mat": "https://engineering.case.edu/sites/default/files/97.mat",
    "IR007_0hp_105.mat": "https://engineering.case.edu/sites/default/files/105.mat",
    "B007_0hp_118.mat": "https://engineering.case.edu/sites/default/files/118.mat",
    "OR007_0hp_130.mat": "https://engineering.case.edu/sites/default/files/130.mat",
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest}")
        return

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def download_physionet(name: str) -> None:
    url = PHYSIONET_ZIPS[name]
    out_dir = RAW_DIR / name
    zip_path = RAW_DIR / f"{name}.zip"
    print(f"\n=== Downloading PhysioNet {name} ===")
    download_file(url, zip_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {out_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"[done] {name} ready in {out_dir}")


def download_cwru() -> None:
    out_dir = RAW_DIR / "cwru"
    print("\n=== Downloading CWRU Bearing Vibration (.mat) ===")
    for fname, url in CWRU_FILES.items():
        try:
            download_file(url, out_dir / fname)
        except Exception as exc:
            print(f"[warn] Failed {fname}: {exc}")
    print(f"[done] CWRU files saved in {out_dir}")


def download_voicebank() -> None:
    from datasets import load_dataset

    out_dir = RAW_DIR / "voicebank"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Downloading VoiceBank+DEMAND 16kHz from Hugging Face ===")
    ds = load_dataset("JacobLinCool/VoiceBank-DEMAND-16k", cache_dir=str(out_dir))
    print(f"[done] Loaded splits: {list(ds.keys())}, cached in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download signal processing datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["mitdb", "nstdb", "cwru", "voicebank", "all"],
        default=["mitdb", "nstdb", "cwru"],
        help="Which datasets to download.",
    )
    args = parser.parse_args()
    selected = (
        ["mitdb", "nstdb", "cwru", "voicebank"]
        if "all" in args.datasets
        else args.datasets
    )

    for ds in selected:
        if ds in PHYSIONET_ZIPS:
            download_physionet(ds)
        elif ds == "cwru":
            download_cwru()
        elif ds == "voicebank":
            download_voicebank()


if __name__ == "__main__":
    main()
