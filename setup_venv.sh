#!/usr/bin/env bash
set -e

echo "========================================================"
echo " PitchIQ: Setting up clean virtual environment (Linux/macOS)"
echo "========================================================"

python3 -m venv .venv
source .venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing pinned requirements..."
python -m pip install -r requirements.txt

echo "Installing PitchIQ in editable mode..."
python -m pip install -e .

echo ""
echo "========================================================"
echo " Setup Complete! Activate using: source .venv/bin/activate"
echo " Start platform: python start_pitchiq.py"
echo "========================================================"
