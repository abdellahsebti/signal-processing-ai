"""Interactive setup and launcher for the Through-Wall Wi-Fi CSI Denoiser.

Asks whether you are on Windows or Linux, clones the repo if needed, creates
.venv, installs dependencies, explains accepted CSI file formats, and runs
src.denoise_csi with the latest flagship model:
    checkpoints/csi_2d_pro_stage3_best.pt  (ResUNet2DPro, base_channels=64)

Run:
    python setup_and_run.py
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import subprocess
import sys

REPO_URL = "https://github.com/abdellahsebti/signal-processing-ai.git"
REPO_DIR_NAME = "signal-processing-ai"
DEFAULT_CKPT = Path("checkpoints") / "csi_2d_pro_stage3_best.pt"


def _ask_os() -> str:
    detected = "windows" if platform.system().lower().startswith("win") else "linux"
    print("\n=== Wi-Fi CSI Denoiser — Interactive Setup ===")
    print(f"Detected OS: {detected.capitalize()}")
    print("Which operating system are you using?")
    print("  1) Windows (PowerShell)")
    print("  2) Linux / macOS (Bash)")
    choice = input(f"Enter 1 or 2 [default: {'1' if detected == 'windows' else '2'}]: ").strip()
    if choice == "1":
        return "windows"
    if choice == "2":
        return "linux"
    return detected


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _ensure_repo() -> Path:
    cwd = Path.cwd()
    if (cwd / "src" / "denoise_csi.py").is_file():
        print(f"Using existing repository at: {cwd}")
        return cwd
    target = cwd / REPO_DIR_NAME
    if (target / "src" / "denoise_csi.py").is_file():
        print(f"Using existing repository at: {target}")
        return target
    print(f"\nCloning repository from {REPO_URL} ...")
    _run(["git", "clone", REPO_URL, str(target)])
    return target


def _setup_venv(repo_dir: Path, os_name: str) -> Path:
    venv_dir = repo_dir / ".venv"
    venv_py = (venv_dir / "Scripts" / "python.exe") if os_name == "windows" else (venv_dir / "bin" / "python")
    if not venv_py.is_file():
        print(f"\nCreating virtual environment at: {venv_dir}")
        _run([sys.executable, "-m", "venv", str(venv_dir)])
    else:
        print(f"\nVirtual environment already exists: {venv_dir}")

    print("\nInstalling required packages...")
    _run([str(venv_py), "-m", "pip", "install", "--upgrade", "pip"])
    req = repo_dir / "requirements.txt"
    if req.is_file():
        _run([str(venv_py), "-m", "pip", "install", "-r", str(req)])
    else:
        _run([str(venv_py), "-m", "pip", "install", "torch", "numpy", "scipy", "matplotlib"])
    return venv_py


def _print_file_guide() -> None:
    print(
        "\n=== What Kind of File You Must Give ===\n"
        "Accepted formats:\n"
        "  • .npy  — NumPy 2D array of CSI amplitudes, shape (C, T) or (T, C)\n"
        "  • .csv  — Comma-separated numeric matrix (no text headers)\n"
        "  • .mat  — MATLAB file containing 'CSIamp' (or first 2D/3D numeric array)\n\n"
        "What gets handled automatically:\n"
        "  • Auto-orientation to (channels, time)\n"
        "  • Resampling any subcarrier count (e.g. 30, 56, 64, 114, 342) to 90\n"
        "  • Per-subcarrier DC removal and unit-variance normalization\n"
        "  • Long captures (> 256 packets) via 50% overlapping Hann-window blending\n"
        "  • Automatic GPU (CUDA) or CPU selection\n"
    )


def main() -> None:
    os_name = _ask_os()
    repo_dir = _ensure_repo()
    venv_py = _setup_venv(repo_dir, os_name)
    _print_file_guide()

    ckpt = repo_dir / DEFAULT_CKPT
    if not ckpt.is_file():
        print(f"WARNING: Default checkpoint not found at: {ckpt}")
        print("Make sure you placed csi_2d_pro_stage3_best.pt inside checkpoints/ or pulled it from the repo.")

    raw_in = input("Enter path to your CSI file (.npy / .csv / .mat) [or press Enter to exit]: ").strip().strip('"')
    if not raw_in:
        if os_name == "windows":
            print("\nReady! Later run:\n  .\\.venv\\Scripts\\python.exe -m src.denoise_csi --input your_file.npy --plot")
        else:
            print("\nReady! Later run:\n  ./.venv/bin/python -m src.denoise_csi --input your_file.npy --plot")
        return

    cmd = [
        str(venv_py),
        "-m",
        "src.denoise_csi",
        "--input",
        raw_in,
        "--checkpoint",
        str(ckpt),
        "--arch",
        "resunet2d_pro",
        "--base-channels",
        "64",
        "--plot",
    ]
    _run(cmd, cwd=repo_dir)
    print("\nDone! Your denoised file (.npy) and before/after comparison plot (.png) are saved next to your input file.")


if __name__ == "__main__":
    main()
