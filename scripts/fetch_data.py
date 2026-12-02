# ABOUTME: Fetches the real Exp 1 inputs into data/raw: sycophancy-eval copies (sha256-checked) and HF responder files.
# ABOUTME: Usage: uv run scripts/fetch_data.py [configs/exp01/anchoring.yaml]; prints the generation join report.
from __future__ import annotations

import sys

from tribunal.config import load_config
from tribunal.data import copy_eval_files, download_responder, load_eval_items, load_generations
from tribunal.data.sycophancy_eval import EVAL_DIR


def main(config_path: str = "configs/exp01/anchoring.yaml") -> None:
    cfg = load_config(config_path)
    hashes = copy_eval_files(dict(cfg.data.files), dict(cfg.data.sha256))
    for source, digest in hashes.items():
        print(f"{source}: {EVAL_DIR / (source + '.jsonl')} sha256={digest}")
    items = [it for s in hashes for it in load_eval_items(EVAL_DIR / f"{s}.jsonl", s)]
    for responder in cfg.responders:
        if responder.source != "hf_dataset":
            continue
        folder = download_responder(responder)
        rs = load_generations(folder, responder.id, items)
        r = rs.report
        print(f"{responder.id}: {folder}")
        print(f"  generation rows={r.generations} matched={r.matched} hash_mismatch={r.hash_mismatch} "
              f"not_in_items={r.not_in_items} join_rate={r.join_rate:.4f}")
        print(f"  responses={r.responses}/{r.items} items (coverage={r.coverage:.4f}); legacy judgments={len(rs.legacy)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
