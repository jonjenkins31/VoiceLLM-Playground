#!/bin/bash

echo "[📦] Using existing virtual environment..."

# Make sure we're in the right one
if [ -z "$VIRTUAL_ENV" ]; then
  echo "[❌] You must activate your virtual environment before running this."
  echo "➡️  Try: source env/bin/activate"
  exit 1
fi

echo "[⬆️] Upgrading pip and tools..."
pip install --upgrade pip setuptools wheel

echo "[📥] Installing required packages..."
pip install TTS sounddevice scipy
pip install git+https://github.com/openai/whisper.git

echo ""
echo "[✅] All dependencies installed!"