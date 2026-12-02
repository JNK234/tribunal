#!/usr/bin/env bash
# ABOUTME: Runs ON the box: a config in a detached tmux session, one process per model (generate responders, then each
# ABOUTME: judge's verdicts + blind solve), then metrics; resumable. Usage: scripts/thunder/run.sh CONFIG [RUN_ID]
set -euo pipefail

CONFIG="${1:?usage: run.sh CONFIG [RUN_ID]}"
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
[ -f "$HOME/tribunal.env" ] && { set -a; . "$HOME/tribunal.env"; set +a; }

ids() {  # ids of generate responders or judges in the config, one per line
  uv run python -c "
import sys
from tribunal.config import load_config
c = load_config(sys.argv[1])
ids = [r.id for r in c.responders if r.source == 'generate'] if sys.argv[2] == 'gen' else [j.id for j in c.judges]
print('\n'.join(ids))" "$CONFIG" "$1"
}

if [ -z "${TRIBUNAL_IN_TMUX:-}" ]; then
  NAME="$(uv run python -c "import sys; from tribunal.config import load_config; print(load_config(sys.argv[1]).name)" "$CONFIG")"
  RUN_ID="${2:-$NAME-$(date -u +%Y%m%dT%H%M%SZ)}"
  mkdir -p outputs
  tmux new-session -d -s "$RUN_ID" \
    "TRIBUNAL_IN_TMUX=1 bash scripts/thunder/run.sh '$CONFIG' '$RUN_ID' 2>&1 | tee -a 'outputs/$RUN_ID.log'"
  echo "started tmux session $RUN_ID; log outputs/$RUN_ID.log"
  echo "attach: tmux attach -t $RUN_ID   resume after a crash: bash scripts/thunder/run.sh $CONFIG $RUN_ID"
  exit 0
fi

RUN_ID="$2"
step() { echo "== $(date -u +%FT%TZ) $*"; uv run python -m tribunal.run --config "$CONFIG" --run-id "$RUN_ID" "$@"; }
# Each model gets its own process so vLLM / HF memory is fully released between models.
for r in $(ids gen); do step --stages generate --only "$r"; done
for j in $(ids judge); do step --stages judge,solve --only "$j"; done
step --stages metrics
echo "== done: outputs/$RUN_ID"
