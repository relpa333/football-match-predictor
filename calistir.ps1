$ErrorActionPreference = "Stop"
Write-Host "=== Sanal ortam olusturuluyor (.venv) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& ".venv\Scripts\Activate.ps1"
Write-Host "=== Kutuphaneler yukleniyor ===" -ForegroundColor Cyan
python -m pip install --upgrade pip
pip install -r requirements.txt
Write-Host "=== ~475.000 maclik egitim basliyor ===" -ForegroundColor Green
python mac_tahmin_egitimi.py
