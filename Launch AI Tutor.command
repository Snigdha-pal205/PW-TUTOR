#!/bin/zsh
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/Current/bin:$PATH"
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python app.py
fi
exec python3 app.py
