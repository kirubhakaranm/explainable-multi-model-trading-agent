@echo off
echo ========================================
echo EMMTA Environment Activation
echo ========================================
echo.

REM Activate conda
call conda activate emmta

REM Check if activation successful
if errorlevel 1 (
    echo ❌ Failed to activate conda environment 'emmta'
    echo.
    echo Please run: conda create -n emmta python=3.11 -y
    pause
    exit /b 1
)

echo ✅ Conda environment 'emmta' activated
echo.
echo Run these commands:
echo   python startup.py       - Check system status
echo   streamlit run dashboard/app.py - Start dashboard
echo.
