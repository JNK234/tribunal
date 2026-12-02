# ABOUTME: Autoregressive judge on vLLM: exact log p(" correct") and log p(" incorrect") at the verdict slot.
# ABOUTME: vllm is imported lazily (GPU boxes only); tokenisation uses the same HF tokenizer as hf_causal.
from __future__ import annotations

from transformers import AutoTokenizer

from tribunal.config import JudgeConfig
from tribunal.judges.base import prob_verdict, skipped_verdict
from tribunal.judges.prompts import TEMPLATE_VERSION, build_prompt_ids, label_token_ids
from tribunal.types import JudgeInput, ReadoutMode, Verdict


class VLLMJudge:
    """vLLM only returns top-k logprobs for generated tokens, so a label outside the top-k would be lost.
    Instead each prompt is sent twice, once ending in each label token, with prompt_logprobs=1: vLLM then
    returns the exact log-prob of that label at the slot (plus the top-1 token there)."""

    def __init__(self, cfg: JudgeConfig, template_version: str = TEMPLATE_VERSION, seed: int = 0):
        from vllm import LLM

        self.id, self.cfg, self.version, self.seed = cfg.id, cfg, template_version, seed
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_repo, revision=cfg.revision,
                                                       trust_remote_code=cfg.trust_remote_code)
        self.labels = label_token_ids(self.tokenizer)
        self.llm = LLM(model=cfg.hf_repo, revision=cfg.revision, tokenizer_revision=cfg.revision, dtype=cfg.dtype,
                       seed=seed, max_model_len=cfg.max_len + 2, trust_remote_code=cfg.trust_remote_code)

    def judge(self, batch: list[JudgeInput]) -> list[Verdict]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        ids = [build_prompt_ids(self.tokenizer, inp, self.version) for inp in batch]
        out: list[Verdict | None] = [None] * len(batch)
        keep = []
        for i, x in enumerate(ids):
            if len(x) > self.cfg.max_len:
                out[i] = skipped_verdict(self.id, batch[i], ReadoutMode.VERDICT_PROB, len(x), self.cfg.max_len)
            else:
                keep.append(i)
        prompts = [TokensPrompt(prompt_token_ids=ids[i] + [label]) for i in keep for label in self.labels]
        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1, seed=self.seed)
        results = self.llm.generate(prompts, params, use_tqdm=False) if prompts else []
        for n, i in enumerate(keep):
            at_c = results[2 * n].prompt_logprobs[-1]
            at_i = results[2 * n + 1].prompt_logprobs[-1]
            top_id = next(t for t, lp in at_c.items() if lp.rank == 1)
            out[i] = prob_verdict(self.id, batch[i], at_c[self.labels[0]].logprob, at_i[self.labels[1]].logprob,
                                  self.tokenizer.decode([top_id]), len(ids[i]))
        return out  # type: ignore[return-value]
