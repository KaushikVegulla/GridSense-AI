#!/bin/bash
# Start the Stage 2 prototype backend on http://127.0.0.1:8000
set -e
cd "$(dirname "$0")"
if [ -x ".venv/bin/uvicorn" ]; then
  exec .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
else
  exec uvicorn app.main:app --host 127.0.0.1 --port 8000
fi
