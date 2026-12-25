#!/bin/zsh
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
if [[ ! -x ".venv/bin/python" ]]; then
  echo "The Python environment is missing. Open Terminal in this folder and follow README.md setup instructions."
  read -r "?Press Return to close..."
  exit 1
fi
".venv/bin/python" gesture_mouse.py
STATUS=$?
if [[ $STATUS -ne 0 ]]; then
  echo
  echo "The app exited with an error (code $STATUS). See the message above."
  read -r "?Press Return to close..."
fi
