# Deepfake Detection Dashboard

A Flask-based web app for uploading a video and viewing a deepfake analysis result. The app starts fast and works even if the ML model is unavailable by using a safe demo predictor.

## Features
- Dark, modern dashboard UI with drag/drop upload
- Result page with confidence, video playback, and quick actions
- Health endpoint `/health`
- No on-disk storage of uploads (kept in memory and discarded)

## Quick start (Windows PowerShell)
```powershell
# 1) Create and activate a virtual env (recommended)
python -m venv .venv
. .venv\Scripts\Activate.ps1

# 2) Install minimal dependencies
pip install -r requirements.txt

# 3) Run the app (development)
python app.py
# Open http://127.0.0.1:8000
```

## Production serve (Waitress)
```powershell
# From the project root
. .venv\Scripts\Activate.ps1
waitress-serve --listen=*:8000 app:app
```

## Enabling the real model (optional)
The repo runs in a demo mode by default. To enable real inference:
- Install heavy dependencies (choose versions appropriate for your system):
  - `pip install tensorflow opencv-python h5py numpy`
- Place the model file at `models/mobilenet_lstm_best.h5`.
- Restart the server. If the model loads successfully, predictions will use it.

If model loading fails with messages like `bad marshal data (unknown type code)`, re-export the model in the original environment as a Keras SavedModel or provide any required `custom_objects` for `load_model`.

## Notes
- Uploaded videos are never written to disk; they are stored in-memory briefly and served via `/preview/<token>`.
- Re-analyze uses that token and does not re-upload.
- For troubleshooting, check the terminal logs.
