#!/usr/bin/env bash
# Deploy the read-only demo to a free Hugging Face static Space.
#
# Prerequisites (one time):
#   1. A free account at https://huggingface.co
#   2. Log in on this machine:   hf auth login
#
# Usage:
#   scripts/deploy_huggingface.sh <your-hf-username>/<space-name>
#   e.g. scripts/deploy_huggingface.sh alice/llm-checkpoint
#
# Builds the static site (python -m app.static_site), creates the Space if it
# does not exist (public, static SDK, free on every account) and uploads it to
#   https://huggingface.co/spaces/<your-hf-username>/<space-name>
#
# For a server-backed demo instead, see the Dockerfile (Docker Spaces need a
# paid Hugging Face plan; other Docker hosts work too).
set -euo pipefail

SPACE="${1:-}"
if [[ ! "$SPACE" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  echo "Usage: $0 <hf-username>/<space-name>" >&2
  exit 2
fi
command -v hf >/dev/null || { echo "Install the Hugging Face CLI: pip install -U huggingface_hub" >&2; exit 1; }
hf auth whoami >/dev/null 2>&1 || { echo "Not logged in. Run: hf auth login" >&2; exit 1; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON=python3
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "Building the static site…"
(cd "$ROOT" && "$PYTHON" -m app.static_site --out "$STAGE/site")
cp "$ROOT/deploy/huggingface/README.md" "$STAGE/site/README.md"

echo "Creating Space $SPACE (if needed)…"
hf repos create "$SPACE" --type space --sdk static --public --exist-ok

echo "Uploading…"
hf upload "$SPACE" "$STAGE/site" . --type space \
  --commit-message "Deploy LLM Checkpoint demo ($(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo local))"

# Lower-cased with tr: macOS ships bash 3.2, which has no ${VAR,,}.
DIRECT="$(printf '%s' "${SPACE%%/*}-${SPACE##*/}" | tr '[:upper:]_.' '[:lower:]--')"
echo
echo "Done. Your demo:"
echo "  https://huggingface.co/spaces/$SPACE"
echo "  (direct link: https://$DIRECT.static.hf.space)"
