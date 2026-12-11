#!/usr/bin/env bash
# Entry point viam-server runs for this module. Builds a Python env on first run
# (installing Python 3.12 with uv if the machine has no suitable Python).
set -euo pipefail
cd "$(dirname "$0")"
ENV_DIR="${VIAM_MODULE_DATA:-$PWD}/.venv"
if [ ! -x "$ENV_DIR/bin/python" ] || ! "$ENV_DIR/bin/python" -c 'import mujoco, viam, PIL' 2>/dev/null; then
  rm -rf "$ENV_DIR"
  PY=""
  for c in "$(command -v brew >/dev/null && brew --prefix)/opt/python@3.12/bin/python3.12" python3.12 python3.11 python3.13 python3.10 python3; do
    if [ -n "$c" ] && command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' 2>/dev/null \
       && "$c" -m venv --help >/dev/null 2>&1; then PY="$c"; break; fi
  done
  if [ -n "$PY" ] && "$PY" -m venv "$ENV_DIR" 2>/dev/null && [ -x "$ENV_DIR/bin/pip" ]; then
    "$ENV_DIR/bin/pip" install -q --upgrade pip
    "$ENV_DIR/bin/pip" install -q -r requirements.txt
  else
    echo "No usable Python venv here; building the environment with uv" >&2
    rm -rf "$ENV_DIR"
    export UV_INSTALL_DIR="${VIAM_MODULE_DATA:-$HOME}/.uvbin"
    command -v uv >/dev/null || [ -x "$UV_INSTALL_DIR/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh -s -- -q
    UV="$(command -v uv || echo "$UV_INSTALL_DIR/uv")"
    "$UV" venv --clear --python 3.12 "$ENV_DIR"
    "$UV" pip install -q --python "$ENV_DIR/bin/python" -r requirements.txt
  fi
fi
exec "$ENV_DIR/bin/python" src/main.py "$@"
