#!/usr/bin/env bash
# Uso: ./run.sh seed | ./run.sh app | ./run.sh search "..." | ./run.sh index ~/pasta
set -e
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -r requirements.txt; }
CMD="${1:-app}"; shift || true
if [ "$CMD" = "app" ]; then
  exec .venv/bin/python app.py
else
  exec .venv/bin/python cli.py "$CMD" "$@"
fi
