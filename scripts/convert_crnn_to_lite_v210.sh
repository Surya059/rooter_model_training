#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPT="$ROOT_DIR/tools/paddle_lite/opt_linux"

MODEL_DIR="${1:-$ROOT_DIR/inference/rooter_crnn_rec}"
OUT_DIR="${2:-$ROOT_DIR/inference/rooter_crnn_rec_lite}"

MODEL_FILE="$MODEL_DIR/inference.pdmodel"
PARAM_FILE="$MODEL_DIR/inference.pdiparams"

mkdir -p "$OUT_DIR"

"$OPT" \
  --model_file="$MODEL_FILE" \
  --param_file="$PARAM_FILE" \
  --valid_targets=arm \
  --optimize_out="$OUT_DIR/rec_crnn"

echo "Lite model: $OUT_DIR/rec_crnn.nb"
