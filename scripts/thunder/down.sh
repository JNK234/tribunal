#!/usr/bin/env bash
# ABOUTME: Deletes a Thunder instance after you retype its id (disk and outputs on it are lost; run pull.sh first).
# ABOUTME: Usage: scripts/thunder/down.sh INSTANCE_ID
set -euo pipefail

ID="${1:?usage: down.sh INSTANCE_ID}"
TNR="${TNR:-$(command -v tnr || echo "$HOME/.local/bin/tnr")}"

"$TNR" status --no-wait
echo "Deleting instance $ID destroys its disk. Did you run scripts/thunder/pull.sh $ID ?"
read -r -p "Type the instance id ($ID) to delete it: " answer
[ "$answer" = "$ID" ] || { echo "not deleted"; exit 1; }
"$TNR" delete "$ID"
"$TNR" status --no-wait
