#!/bin/zsh
cd "$(dirname "$0")"
URL="http://127.0.0.1:8777"
if curl -s -o /dev/null "$URL/api/info"; then
  echo "Chat app is already running."
  open "$URL"
  exit 0
fi
echo "Loading the model (about 20-60 seconds)..."
(until curl -s -o /dev/null "$URL/api/info"; do sleep 2; done; open "$URL") &
.venv/bin/python serve.py
