#!/usr/bin/env bash
# ABOUTME: Runs ON the Thunder box after push.sh: unpacks the repo to ~/tribunal, installs uv and tmux, uv sync --extra gpu,
# ABOUTME: loads HF_TOKEN / WANDB_API_KEY from ~/tribunal.env in every shell, and checks the eval data hashes.
set -euo pipefail

cd "$HOME"
[ -f tribunal.tar.gz ] && [ -f tribunal.env ] || { echo "missing ~/tribunal.tar.gz or ~/tribunal.env; run push.sh" >&2; exit 1; }
mkdir -p tribunal
tar -xzf tribunal.tar.gz -C tribunal
chmod 600 tribunal.env
grep -q 'tribunal.env' "$HOME/.bashrc" 2>/dev/null || echo 'set -a; . "$HOME/tribunal.env"; set +a' >> "$HOME/.bashrc"
set -a; . "$HOME/tribunal.env"; set +a

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
command -v tmux >/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq tmux; }

cd "$HOME/tribunal"
(cd data/raw/sycophancy-eval && sha256sum -c SHA256SUMS)
uv sync --extra gpu
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
uv run python -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'vllm', vllm.__version__, 'transformers', transformers.__version__)"
echo "ready: cd ~/tribunal && bash scripts/thunder/run.sh configs/exp01/anchoring.yaml"
