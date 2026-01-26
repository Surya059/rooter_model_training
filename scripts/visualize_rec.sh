#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT_DIR/.venv/bin/python"

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$ROOT_DIR/PaddleOCR"
export LD_LIBRARY_PATH="$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cudnn/lib:$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cublas/lib:$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cuda_nvrtc/lib:$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cuda_runtime/lib"

LABELS="$ROOT_DIR/ocr_ground_truth_data_processed_appdict/rec_gt_val.txt"
DATA_DIR="$ROOT_DIR/ocr_ground_truth_data_processed_appdict"
MODEL_DIR="$ROOT_DIR/inference/rooter_ppocrv5_mobile_rec"
DICT="$ROOT_DIR/ocr_ground_truth_data_processed_appdict/ppocr_keys_ocrv5.txt"
OUT_DIR="$ROOT_DIR/reports/rec_vis"

mkdir -p "$OUT_DIR"

"$VENV_PY" "$ROOT_DIR/scripts/visualize_recognition.py" \
  --labels "$LABELS" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUT_DIR" \
  --rec_model_dir "$MODEL_DIR" \
  --rec_char_dict_path "$DICT" \
  --use_gpu True \
  --use_space_char False \
  --rec_image_shape "3,48,320" \
  --rec_algorithm SVTR_LCNet \
  --max_text_length 64 \
  --rec_batch_num 32 \
  --max-samples 200

