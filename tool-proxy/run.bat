@echo off
setlocal
cd /d "%~dp0"

python -c "import fastapi, uvicorn, httpx" >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo Installing dependencies...
    pip install -r requirements.txt
)

echo Starting Tool Calling Proxy GUI...
python gui_app.py
pause

