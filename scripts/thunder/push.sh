#!/usr/bin/env bash
# ABOUTME: Copies the repo (with the sha256-checked eval data), setup.sh and an env file holding HF_TOKEN and
# ABOUTME: WANDB_API_KEY from ~/.secrets to a Thunder instance with tnr scp. Usage: scripts/thunder/push.sh ID
set -euo pipefail

ID="${1:?usage: push.sh INSTANCE_ID}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TNR="${TNR:-$(command -v tnr || echo "$HOME/.local/bin/tnr")}"
SECRETS="${SECRETS:-$HOME/.secrets}"

[ -f "$ROOT/data/raw/sycophancy-eval/answer.jsonl" ] || { echo "run: uv run scripts/fetch_data.py first" >&2; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
COPYFILE_DISABLE=1 tar -C "$ROOT" -czf "$TMP/tribunal.tar.gz" \
  --exclude .venv --exclude outputs --exclude wandb --exclude __pycache__ --exclude .pytest_cache \
  --exclude data/raw/hf --exclude '*.secrets' --exclude .env .
# Only the two keys the runs need; values are never printed.
grep -E '^export (HF_TOKEN|WANDB_API_KEY)=' "$SECRETS" > "$TMP/tribunal.env"
[ "$(wc -l < "$TMP/tribunal.env")" -eq 2 ] || { echo "HF_TOKEN or WANDB_API_KEY missing from $SECRETS" >&2; exit 1; }
chmod 600 "$TMP/tribunal.env"

"$TNR" scp "$TMP/tribunal.tar.gz" "$TMP/tribunal.env" "$ROOT/scripts/thunder/setup.sh" "$ID:"
echo "pushed to instance $ID; next: tnr connect $ID, then bash setup.sh"
