# Creates a Windows Python virtual environment (.venv) and installs project dependencies.
# Run from the project folder in PowerShell:
#   .\setup_venv.ps1

$ErrorActionPreference = "Stop"

# Pick a working Python launcher/executable
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonCmd = "py"
    $pyArgs = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
    $pyArgs = @()
} else {
    Write-Error "Python was not found. Install Python 3.11+ from https://www.python.org/downloads/windows/ and check 'Add python.exe to PATH'."
    exit 1
}

Write-Host "Creating .venv..." -ForegroundColor Cyan
& $pythonCmd @pyArgs -m venv .venv

Write-Host "Activating .venv..." -ForegroundColor Cyan
& ".\.venv\Scripts\Activate.ps1"

Write-Host "Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

Write-Host "Installing requirements.txt..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "`nDone! Your virtual environment is ready at .venv" -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  python scripts/generate_synthetic.py --samples 5000 --length 2048 --fs 500"
Write-Host "  python scripts/download_data.py --datasets mitdb nstdb cwru"
