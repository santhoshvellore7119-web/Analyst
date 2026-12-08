@echo off
echo ========================================================
echo  PitchIQ: Setting up clean virtual environment (Windows)
echo ========================================================

python -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment. Ensure Python 3.10-3.12 is installed.
    exit /b 1
)

call .venv\Scripts\activate.bat
echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing pinned requirements...
python -m pip install -r requirements.txt

echo Installing PitchIQ in editable mode...
python -m pip install -e .

echo.
echo ========================================================
echo  Setup Complete! Activate using: .venv\Scripts\activate
echo  Start platform: python start_pitchiq.py
echo ========================================================
