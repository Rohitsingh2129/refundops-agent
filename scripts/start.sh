#!/bin/sh
# single port docker hosts give you one port, so the api runs
# inside on 8000 and the ui takes the public port
set -e
export API_URL=http://127.0.0.1:8000
uvicorn app.api:api --host 127.0.0.1 --port 8000 &
until python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null; do
  sleep 1
done
export GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT="${PORT:-7860}"
exec python ui/app.py
