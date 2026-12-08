#!/bin/bash
# One-time setup for the GitHub RAG Assistant on macOS. Run from this folder:  bash setup.sh
set -e
cd "$(dirname "$0")"

ok_python() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }

find_python() {
  for c in python3.13 python3.12 python3.11 python3.10 \
           /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.10 \
           /usr/local/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.11 /usr/local/bin/python3.10 \
           /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
           /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
           /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
    if command -v "$c" >/dev/null 2>&1 && ok_python "$c"; then command -v "$c"; return 0; fi
  done
  return 1
}

echo "==> Looking for Python 3.10 or newer (the Mac's built-in 3.9 is too old for LlamaIndex)"
PY="$(find_python || true)"
if [ -z "$PY" ]; then
  BREW="$(command -v brew || ls /opt/homebrew/bin/brew /usr/local/bin/brew 2>/dev/null | head -1 || true)"
  CONDA="$(command -v mamba || command -v conda || ls "$HOME"/miniforge3/bin/conda "$HOME"/mambaforge/bin/conda "$HOME"/miniconda3/bin/conda "$HOME"/anaconda3/bin/conda /opt/homebrew/Caskroom/miniforge/base/bin/conda /opt/anaconda3/bin/conda /opt/miniconda3/bin/conda 2>/dev/null | head -1 || true)"
  if [ -n "$BREW" ]; then
    echo "Installing Python 3.12 with Homebrew"
    "$BREW" install python@3.12
    PY="$("$BREW" --prefix)/bin/python3.12"
  elif [ -n "$CONDA" ]; then
    echo "Creating a Python 3.12 environment with $(basename "$CONDA")"
    "$CONDA" create -y -q -p ./.conda-py python=3.12
    PY="$PWD/.conda-py/bin/python"
  else
    echo "No Python 3.10+ found, and neither Homebrew nor conda is available."
    echo "Install Python 3.12 from https://www.python.org/downloads/ and run this script again."
    exit 1
  fi
fi
echo "Using $PY ($("$PY" --version))"

echo "==> Creating virtual environment (.venv) and installing packages (a few minutes)"
if [ -d .venv ] && ! ok_python .venv/bin/python; then
  echo "Removing the old Python 3.9 environment"
  rm -rf .venv
fi
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q

echo "==> Running tests"
python -m pytest -q

echo "==> Checking Ollama"
if ! command -v ollama >/dev/null; then
  BREW="$(command -v brew || ls /opt/homebrew/bin/brew /usr/local/bin/brew 2>/dev/null | head -1 || true)"
  if [ -n "$BREW" ]; then
    "$BREW" install ollama
  else
    echo "Ollama is not installed and Homebrew is not available."
    echo "Download it from https://ollama.com/download, open the app once, then run this script again."
    exit 1
  fi
fi
if ! curl -s http://localhost:11434/api/tags >/dev/null; then
  echo "Starting the Ollama server in the background"
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  sleep 4
fi

echo "==> Downloading the llama3.2 model (about 2 GB, first time only)"
ollama pull llama3.2

echo "==> Done. Starting the app. Press Ctrl+C to stop it."
streamlit run app.py
