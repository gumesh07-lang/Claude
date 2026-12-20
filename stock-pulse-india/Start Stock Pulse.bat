@echo off
rem Double-click to start the Stock Pulse India dashboard. Close this window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run: setting up. This takes a few minutes...
  python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
echo Starting Stock Pulse India... your browser will open in a few seconds.
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false
pause
