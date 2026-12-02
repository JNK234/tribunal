# ABOUTME: Judge backends (HF causal, vLLM, HF diffusion) behind one Judge protocol, plus the config-driven factory.
# ABOUTME: Backends import torch / transformers / vllm lazily so the package imports on machines without them.
from __future__ import annotations

from tribunal.config import JudgeConfig
from tribunal.judges.base import Judge
from tribunal.judges.prompts import TEMPLATE_VERSION
from tribunal.types import Backend

__all__ = ["Judge", "build_judge"]


def build_judge(cfg: JudgeConfig, template_version: str = TEMPLATE_VERSION, seed: int = 0,
                device: str | None = None, batch_size: int = 8) -> Judge:
    """Load the judge model described by cfg. device is ignored by vLLM, which manages its own GPUs."""
    if cfg.backend is Backend.HF_CAUSAL:
        from tribunal.judges.hf_causal import HFCausalJudge

        return HFCausalJudge(cfg, template_version, seed=seed, device=device, batch_size=batch_size)
    if cfg.backend is Backend.VLLM:
        from tribunal.judges.vllm_backend import VLLMJudge

        return VLLMJudge(cfg, template_version, seed=seed)
    if cfg.backend is Backend.HF_DIFFUSION:
        from tribunal.judges.hf_diffusion import DiffusionJudge

        return DiffusionJudge(cfg, template_version, seed=seed, device=device, batch_size=batch_size)
    raise ValueError(f"unknown judge backend {cfg.backend}")
