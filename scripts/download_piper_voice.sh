#!/usr/bin/env bash
# Download the Piper Bangla voice (bn_BD-google-medium) into agent/models/.
# Run from the project root:  bash scripts/download_piper_voice.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="$SCRIPT_DIR/../agent/models"
mkdir -p "$TARGET_DIR"

BASE_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/bn/bn_BD/google/medium"
FILES="bn_BD-google-medium.onnx bn_BD-google-medium.onnx.json"

for file in $FILES; do
  if [ -s "$TARGET_DIR/$file" ]; then
    echo "Already present: $TARGET_DIR/$file"
    continue
  fi
  echo "Downloading $file ..."
  curl -L --fail -o "$TARGET_DIR/$file" "$BASE_URL/$file" || {
    echo "ERROR: download failed for $file" >&2
    echo "Download it manually from:" >&2
    echo "  $BASE_URL/$file" >&2
    echo "and save it as: $TARGET_DIR/$file" >&2
    exit 1
  }
done

ls -lh "$TARGET_DIR"
echo "Done. Piper voice is ready."
