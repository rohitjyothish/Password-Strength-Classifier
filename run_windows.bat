@echo off
setlocal

cd /d %~dp0

where python >nul 2>nul
if errorlevel 1 (
  echo Python not found in PATH. Please install Python 3 and add it to PATH.
  pause
  exit /b 1
)

if not exist .venv (
  python -m venv .venv
)

call .venv\Scripts\activate

python -m pip install -r requirements.txt

if not exist models (
  mkdir models
)

if not exist models\dl_bilstm.keras (
  echo Training model first time...
  python -m src.train_dl --data data\processed\password_strength_clean.csv --model bilstm --epochs 3 --batch-size 128
)

streamlit run app.py

endlocal
