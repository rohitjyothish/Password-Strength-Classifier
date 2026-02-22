#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "Error: python3 or python not found in PATH. Install Python 3 and try again." >&2
  exit 1
fi

VENV_DIR=".venv"
USE_VENV=1

if [[ "${NO_VENV:-}" == "1" ]]; then
  USE_VENV=0
fi

if [[ $USE_VENV -eq 1 ]]; then
  if [[ ! -d "$VENV_DIR" ]]; then
    if ! "$PYTHON_BIN" -m venv "$VENV_DIR"; then
      echo "Warning: venv creation failed. Falling back to system Python." >&2
      USE_VENV=0
    fi
  fi

  if [[ $USE_VENV -eq 1 ]]; then
    if [[ -f "$VENV_DIR/bin/activate" ]]; then
      # shellcheck disable=SC1091
      source "$VENV_DIR/bin/activate"
      PYTHON_BIN="python"
    else
      echo "Warning: venv activation script not found. Falling back to system Python." >&2
      USE_VENV=0
    fi
  fi
fi

"$PYTHON_BIN" -m pip install -r requirements.txt

DATA_PATH="${1:-data/sample_passwords.csv}"
MODEL_TYPE="${2:-bilstm}"

if [[ ! -d models ]] || [[ -z "$(ls -1 models 2>/dev/null)" ]]; then
  "$PYTHON_BIN" -m src.train_dl --data "$DATA_PATH" --model "$MODEL_TYPE" --epochs 10
fi

"$PYTHON_BIN" -m streamlit run app.py
