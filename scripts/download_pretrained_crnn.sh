#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT_DIR/pretrained"
ARCHIVE="$OUT_DIR/rec_mv3_none_bilstm_ctc_v2.0_train.tar"
URL="https://paddleocr.bj.bcebos.com/dygraph_v2.0/en/rec_mv3_none_bilstm_ctc_v2.0_train.tar"

mkdir -p "$OUT_DIR"

echo "Downloading CRNN pretrained model..."
curl -L -C - -o "$ARCHIVE" "$URL"

cd "$OUT_DIR"
tar -xf "$ARCHIVE"
echo "Extracted to $OUT_DIR/rec_mv3_none_bilstm_ctc_v2.0_train"
