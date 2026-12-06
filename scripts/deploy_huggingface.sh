#!/usr/bin/env bash
# Deploy the read-only demo to a Hugging Face Space.
#
# Prerequisites (one time):
#   1. A free account at https://huggingface.co
#   2. Log in on this machine:   hf auth login    (paste a token with "write" access)
#
# Usage:
#   scripts/deploy_huggingface.sh <your-hf-username>/<space-name>
#   e.g. scripts/deploy_huggingface.sh alice/llm-checkpoint
#
# The Space is created if it does not exist (public, Docker SDK), then the demo
# files are uploaded. Hugging Face builds the Dockerfile and serves the app at
#   https://huggingface.co/spaces/<your-hf-username>/<space-name>
set -euo pipefail

SPACE="${1:-}"
if [[ ! "$SPACE" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  echo "Usage: $0 <hf-username>/<space-name>" >&2
  exit 2
fi
command -v hf >/dev/null || { echo "Install the Hugging Face CLI: pip install -U huggingface_hub" >&2; exit 1; }
hf auth whoami >/dev/null 2>&1 || { echo "Not logged in. Run: hf auth login" >&2; exit 1; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# Only what the container needs, plus the Space's own README (its config).
cp "$ROOT/Dockerfile" "$ROOT/.dockerignore" "$ROOT/requirements.txt" "$STAGE/"
cp -R "$ROOT/app" "$ROOT/datasets" "$ROOT/prompts" "$ROOT/demo" "$STAGE/"
cp "$ROOT/deploy/huggingface/README.md" "$STAGE/README.md"
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} +

echo "Creating Space $SPACE (if needed)…"
hf repos create "$SPACE" --type space --sdk docker --public --exist-ok

echo "Uploading files…"
hf upload "$SPACE" "$STAGE" . --type space \
  --commit-message "Deploy LLM Checkpoint demo ($(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo local))"

echo
echo "Done. Hugging Face is now building the image (about 2–3 minutes)."
echo "Your demo: https://huggingface.co/spaces/$SPACE"
