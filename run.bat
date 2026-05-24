@echo off
REM Launcher for Sarah's Diabetes 30-Day Readmission Predictor
setlocal
title Diabetes Readmission Predictor (Sarah)
cd /d "%~dp0"

echo ========================================
echo  Diabetes 30-Day Readmission Predictor
echo  Sarah Yasser
echo ========================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [error] Python is not on PATH. Install Python 3.12 first.
    pause
    exit /b 1
)

echo [1/2] Syncing dependencies (quiet)...
python -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    echo [error] pip install failed. See messages above.
    pause
    exit /b 1
)

echo [2/2] Starting Flask app on http://127.0.0.1:5000 ...
python app.py
endlocal
pause
