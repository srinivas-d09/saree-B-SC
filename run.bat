@echo off
if not exist venv ( python -m venv venv )
call venv\Scripts\activate
pip install -r requirements.txt
if not exist .env ( copy .env.example .env & echo Open .env, paste your Gemini key, then run run.bat again. & notepad .env & exit /b )
if not exist chroma_db ( python ingest.py )
start http://127.0.0.1:8000
uvicorn api:app
