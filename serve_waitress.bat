@echo off
setlocal
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
)
call .venv\Scripts\activate
pip install -r requirements.txt
echo Starting with Waitress on http://127.0.0.1:8000 ...
waitress-serve --listen=*:8000 app:app
