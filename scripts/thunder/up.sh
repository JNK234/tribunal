#!/usr/bin/env bash
# ABOUTME: Creates a Thunder Compute GPU instance for tribunal runs (paid; tnr asks to confirm) and prints next steps.
# ABOUTME: Usage: scripts/thunder/up.sh [gpu=h100] [num_gpus=1] [disk_gb=300]
set -euo pipefail

GPU="${1:-h100}"
NUM_GPUS="${2:-1}"
DISK="${3:-300}"  # six judge checkpoints + two responder models + the venv need ~150 GB

TNR="${TNR:-$(command -v tnr || echo "$HOME/.local/bin/tnr")}"
"$TNR" create --gpu "$GPU" --num-gpus "$NUM_GPUS" --disk "$DISK"
"$TNR" status --no-wait

cat <<EOF

Next (ID = the instance id shown above):
  1. scripts/thunder/push.sh ID          # copy code, eval data and keys to the box
  2. tnr connect ID
     bash setup.sh                         # on the box: unpack, uv sync --extra gpu
     cd tribunal && TRIBUNAL_GPU=1 TRIBUNAL_SYCO_DATA=data/raw/sycophancy-eval uv run pytest tests/test_judges_gpu.py
     bash scripts/thunder/run.sh configs/exp01/anchoring.yaml
  3. scripts/thunder/pull.sh ID [RUN_ID]  # back on the Mac
  4. scripts/thunder/down.sh ID           # stop paying
EOF
