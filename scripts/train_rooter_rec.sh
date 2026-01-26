#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT_DIR/.venv/bin/python"
CONFIG="$ROOT_DIR/configs/rooter_ppocrv5_mobile_rec.yml"

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$ROOT_DIR/PaddleOCR"
export LD_LIBRARY_PATH="$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cudnn/lib:$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cublas/lib:$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cuda_nvrtc/lib:$ROOT_DIR/.venv/lib64/python3.9/site-packages/nvidia/cuda_runtime/lib"

cd "$ROOT_DIR/PaddleOCR"

"$VENV_PY" tools/train.py -c "$CONFIG"
