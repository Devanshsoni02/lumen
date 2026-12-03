#!/usr/bin/env bash
# One-time setup for lumen on Ubuntu (WSL2). Safe to re-run.
set -euo pipefail

echo "==> System packages (ffmpeg, unzip)"
sudo apt-get update -qq
sudo apt-get install -y -qq ffmpeg unzip

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv (Python project manager)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v deno >/dev/null 2>&1 && [ ! -x "$HOME/.deno/bin/deno" ]; then
  echo "==> Installing deno (YouTube downloads need a JS runtime now)"
  curl -fsSL https://deno.land/install.sh | sh -s -- -y --no-modify-path >/dev/null
fi
if ! grep -q '.deno/bin' "$HOME/.bashrc" 2>/dev/null; then
  echo 'export PATH="$HOME/.deno/bin:$PATH"' >> "$HOME/.bashrc"
fi
export PATH="$HOME/.deno/bin:$PATH"

if ! grep -q '.local/bin' "$HOME/.bashrc" 2>/dev/null; then
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
fi
export PATH="$HOME/.local/bin:$PATH"

echo "==> Python environment"
cd "$(dirname "$0")"
uv venv -q --allow-existing .venv
uv pip install -q -e . --python .venv/bin/python

echo
echo "All set. Try it:"
echo "  cd $(pwd) && source .venv/bin/activate"
echo "  lumen run https://youtu.be/TLDx-pDU0ns"
echo "  lumen serve"
