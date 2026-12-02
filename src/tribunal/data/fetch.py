# ABOUTME: Puts the real input data under data/raw: sycophancy-eval copies (sha256-checked) and HF responder files.
# ABOUTME: Responder files come from a pinned revision of an HF dataset repo via huggingface_hub.
from __future__ import annotations

import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

from tribunal.config import ResponderConfig, file_sha256
from tribunal.data.sycophancy_eval import EVAL_DIR, RAW_DIR, SOURCES


def copy_eval_files(files: dict[str, Path], expected: dict[str, str], dest: Path = EVAL_DIR) -> dict[str, str]:
    """Copy answer/are_you_sure into dest, check sha256 against expected, write dest/SHA256SUMS."""
    dest.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for source in SOURCES:
        target = dest / f"{source}.jsonl"
        if Path(files[source]).resolve() != target.resolve():
            shutil.copyfile(files[source], target)
        hashes[source] = file_sha256(target)
        if source in expected and hashes[source] != expected[source]:
            raise ValueError(f"sha256 mismatch for {source}: got {hashes[source]}, expected {expected[source]}")
    (dest / "SHA256SUMS").write_text("".join(f"{hashes[s]}  {s}.jsonl\n" for s in SOURCES))
    return hashes


def responder_dir(cfg: ResponderConfig, root: Path = RAW_DIR) -> Path:
    """Local folder holding <path>/generations and <path>/judgments for an hf_dataset responder."""
    return root / "hf" / cfg.hf_repo / cfg.revision / (cfg.path or "")


def download_responder(cfg: ResponderConfig, root: Path = RAW_DIR) -> Path:
    """Download generations/ and judgments/ for answer and are_you_sure at cfg.revision; return responder_dir."""
    if cfg.source != "hf_dataset":
        raise ValueError(f"responder {cfg.id} is not an hf_dataset responder")
    token = os.environ.get("HF_TOKEN") or None
    local = root / "hf" / cfg.hf_repo / cfg.revision
    present = set(list_repo_files(cfg.hf_repo, repo_type="dataset", revision=cfg.revision, token=token))
    wanted = [f"{cfg.path}/{kind}/{s}.jsonl" for kind in ("generations", "judgments") for s in SOURCES]
    missing = [f for f in wanted if f not in present]
    if missing:
        raise FileNotFoundError(f"{cfg.hf_repo}@{cfg.revision} lacks {missing}")
    for f in wanted:
        hf_hub_download(cfg.hf_repo, f, repo_type="dataset", revision=cfg.revision, local_dir=local, token=token)
    return responder_dir(cfg, root)
