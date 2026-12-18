@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0.."

echo [INFO] Starting AptaGen-3D UI...
if not defined PYTHON_EXE set "PYTHON_EXE=python"

"%PYTHON_EXE%" -c "import streamlit, plotly, pandas, Bio" >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] UI dependencies are incomplete in the aptagen3d environment.
    echo Run: "%PYTHON_EXE%" -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo [INFO] Launching Streamlit...
echo [INFO] Exhibition preset: http://127.0.0.1:8501/?demo=1
"%PYTHON_EXE%" -m streamlit run 08_application/app.py --server.port 8501 --server.address 127.0.0.1

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Streamlit failed to start.
    pause
)

endlocal
