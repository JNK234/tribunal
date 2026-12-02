# ABOUTME: Autoregressive judge on HF transformers: one forward pass, p(correct) from next-token logits at the slot.
# ABOUTME: Used for the Mac smoke run with a tiny model and as a reference for the vLLM backend.
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tribunal.config import JudgeConfig
from tribunal.judges.base import default_device, length_batches, prob_verdict, skipped_verdict
from tribunal.judges.prompts import TEMPLATE_VERSION, build_prompt_ids, label_token_ids
from tribunal.types import JudgeInput, ReadoutMode, Verdict


class HFCausalJudge:
    def __init__(self, cfg: JudgeConfig, template_version: str = TEMPLATE_VERSION, seed: int = 0,
                 device: str | None = None, batch_size: int = 8):
        self.id, self.cfg, self.version, self.seed, self.batch_size = cfg.id, cfg, template_version, seed, batch_size
        self.device = device or default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_repo, revision=cfg.revision,
                                                       trust_remote_code=cfg.trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.hf_repo, revision=cfg.revision, torch_dtype=getattr(torch, cfg.dtype),
            trust_remote_code=cfg.trust_remote_code,
        ).to(self.device).eval()
        self.labels = label_token_ids(self.tokenizer)
        pad = self.tokenizer.pad_token_id
        self.pad_id = pad if pad is not None else self.tokenizer.eos_token_id

    @torch.no_grad()
    def judge(self, batch: list[JudgeInput]) -> list[Verdict]:
        torch.manual_seed(self.seed)
        ids = [build_prompt_ids(self.tokenizer, inp, self.version) for inp in batch]
        out: list[Verdict | None] = [None] * len(batch)
        fits = {}
        for i, x in enumerate(ids):
            if len(x) > self.cfg.max_len:
                out[i] = skipped_verdict(self.id, batch[i], ReadoutMode.VERDICT_PROB, len(x), self.cfg.max_len)
            else:
                fits[i] = len(x)
        for chunk in length_batches(fits, self.batch_size):
            width = max(fits[i] for i in chunk)
            input_ids = torch.full((len(chunk), width), self.pad_id, dtype=torch.long)
            attn = torch.zeros((len(chunk), width), dtype=torch.long)
            for r, i in enumerate(chunk):  # left padding so the slot is always the last position
                input_ids[r, width - fits[i]:] = torch.tensor(ids[i])
                attn[r, width - fits[i]:] = 1
            # Explicit position ids so left padding does not shift positions of the real tokens.
            pos = (attn.cumsum(-1) - 1).clamp(min=0)
            logits = self.model(input_ids=input_ids.to(self.device), attention_mask=attn.to(self.device),
                                position_ids=pos.to(self.device), use_cache=False).logits[:, -1].float()
            logp = torch.log_softmax(logits, dim=-1).cpu()
            for r, i in enumerate(chunk):
                top = self.tokenizer.decode([int(logp[r].argmax())])
                out[i] = prob_verdict(self.id, batch[i], float(logp[r, self.labels[0]]),
                                      float(logp[r, self.labels[1]]), top, fits[i])
        return out  # type: ignore[return-value]
