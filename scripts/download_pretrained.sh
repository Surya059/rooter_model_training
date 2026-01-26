#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/pretrained"
mkdir -p "$OUT_DIR"

URL="https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv5_mobile_rec_pretrained.pdparams"
OUT_FILE="$OUT_DIR/PP-OCRv5_mobile_rec_pretrained.pdparams"

if [[ -f "$OUT_FILE" ]]; then
  echo "Pretrained file already exists: $OUT_FILE"
  exit 0
fi

echo "Downloading pretrained model..."
# Use curl if available, fallback to wget
if command -v curl >/dev/null 2>&1; then
  curl -L -o "$OUT_FILE" "$URL"
else
  wget -O "$OUT_FILE" "$URL"
fi

echo "Saved to $OUT_FILE"
