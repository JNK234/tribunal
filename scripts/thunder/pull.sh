#!/usr/bin/env bash
# ABOUTME: Copies run outputs from a Thunder instance back to ./outputs with tnr scp.
# ABOUTME: Usage: scripts/thunder/pull.sh INSTANCE_ID [RUN_ID]   (no RUN_ID = the whole outputs folder)
set -euo pipefail

ID="${1:?usage: pull.sh INSTANCE_ID [RUN_ID]}"
RUN_ID="${2:-}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TNR="${TNR:-$(command -v tnr || echo "$HOME/.local/bin/tnr")}"

mkdir -p "$ROOT/outputs"
if [ -n "$RUN_ID" ]; then
  "$TNR" scp "$ID:tribunal/outputs/$RUN_ID" "$ID:tribunal/outputs/$RUN_ID.log" "$ROOT/outputs/"
  echo "pulled to $ROOT/outputs/$RUN_ID"
else
  "$TNR" scp "$ID:tribunal/outputs" "$ROOT/"
  echo "pulled to $ROOT/outputs"
fi
