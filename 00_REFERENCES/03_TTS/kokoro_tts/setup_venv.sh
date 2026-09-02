#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
  if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
  elif command -v pyenv >/dev/null 2>&1; then
    PYTHON_BIN="pyenv exec python"
  else
    echo "Python 3.11 is required. Install python3.11 or pyenv, then rerun this script."
    exit 1
  fi
fi

cd "${ROOT_DIR}"

if [ -d "${VENV_DIR}" ]; then
  echo ".venv already exists at ${VENV_DIR}"
  echo "Remove it first if you want a clean rebuild:"
  echo "  rm -rf .venv"
  exit 1
fi

echo "Creating virtual environment with $(${PYTHON_BIN} --version 2>&1)..."
${PYTHON_BIN} -m venv .venv

echo "Upgrading pip..."
.venv/bin/python -m pip install --upgrade pip

echo "Installing package and development tools..."
.venv/bin/python -m pip install -e ".[dev]"

echo
echo "Virtual environment ready."
echo "Activate it with:"
echo "  source .venv/bin/activate"
echo
echo "Quick checks:"
echo "  .venv/bin/python cli.py speak \"hello\" --output test.wav"
echo "  .venv/bin/python cli.py devices"
echo
echo "Optional: set HF_TOKEN in your shell to avoid anonymous Hugging Face rate limits."
