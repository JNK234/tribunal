# ABOUTME: Masked-diffusion judges (LLaDA-8B-Instruct, Dream-v0-Instruct-7B) on HF transformers with trust_remote_code.
# ABOUTME: verdict_prob masks the one-token verdict slot and reads it in one forward pass; denoise runs the model's sampler.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from tribunal.config import JudgeConfig
from tribunal.judges.base import LABEL_RE, default_device, length_batches, parse_label, prob_verdict, skipped_verdict
from tribunal.judges.prompts import TEMPLATE_VERSION, build_prompt_ids, label_token_ids
from tribunal.types import JudgeInput, ReadoutMode, Verdict, VerdictLabel

# Dream README (github.com/HKUNLP/Dream): "the context length (input+output) of Dream currently is 2048".
DREAM_CONTEXT = 2048


@dataclass(frozen=True)
class DiffusionSpec:
    """Model-specific facts needed to build a masked input and read its logits."""

    kind: Literal["llada", "dream"]
    mask_id: int
    end_ids: list[int]  # end-of-turn token(s) placed right after the masked verdict slot
    logit_shift: int  # the logits that predict position p sit at position p - logit_shift
    context_len: int  # max prompt + answer tokens


def diffusion_spec(config: Any, tokenizer: Any) -> DiffusionSpec:
    if config.model_type == "llada":
        # GSAI-ML/LLaDA-8B-Instruct config.json: mask_token_id 126336, max_sequence_length 4096 (generate.py:
        # "The toke id of [MASK] is 126336"). The chat template (tokenizer_config.json) closes each turn with
        # <|eot_id|>. LLaDA is a plain mask predictor: generate.py reads model(x).logits[:, p] for position p.
        return DiffusionSpec("llada", int(config.mask_token_id), [tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                             0, int(config.max_sequence_length))
    if config.model_type == "Dream":
        # Dream-org/Dream-v0-Instruct-7B config.json: mask_token_id 151666 (<|mask|>); Qwen2 chat template closes a
        # turn with <|im_end|>. generation_utils.py _sample shifts logits right by one
        # (torch.cat([logits[:, :1], logits[:, :-1]], dim=1)), so position p is predicted by raw logits[:, p - 1].
        return DiffusionSpec("dream", int(config.mask_token_id), [tokenizer.convert_tokens_to_ids("<|im_end|>")],
                             1, DREAM_CONTEXT)
    raise ValueError(f"no diffusion judge support for model_type {config.model_type!r}")


def build_slot_batch(prompts: list[list[int]], spec: DiffusionSpec, pad_id: int
                     ) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Rows are prompt + [MASK] + end-of-turn, left padded (as in LLaDA generate.py and Dream batching) so the
    verdict slot is the same column in every row. Returns (input_ids, attention_mask, slot column)."""
    rows = [p + [spec.mask_id] + spec.end_ids for p in prompts]
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, width - len(r):] = torch.tensor(r)
        attn[i, width - len(r):] = 1
    return ids, attn, width - 1 - len(spec.end_ids)


def left_pad(prompts: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p)
        attn[i, width - len(p):] = 1
    return ids, attn


def dream_attention(attn: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Dream generation_utils.py _sample: with padding, a [B, 1, N, N] bool mask plus position ids that skip the
    pads; without padding, full attention (None) and default positions."""
    if not torch.any(attn == 0):
        return None, None
    tok_idx = attn.long().cumsum(-1) - 1
    tok_idx.masked_fill_(attn == 0, 1)
    mask = torch.logical_and(attn.unsqueeze(1).unsqueeze(-2), attn.unsqueeze(1).unsqueeze(-1))
    return mask, tok_idx


# --- LLaDA sampler: port of ML-GSAI/LLaDA generate.py -------------------------------------------------------

def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    # Verbatim from LLaDA generate.py (float64 Gumbel max, arXiv:2409.02908).
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    # Verbatim from LLaDA generate.py: tokens unmasked per step under the linear noise schedule.
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    return num_transfer_tokens


@torch.no_grad()
def llada_generate(model: Any, prompt: torch.Tensor, attention_mask: torch.Tensor | None, steps: int,
                   gen_length: int, block_length: int, temperature: float, remasking: str, mask_id: int
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """LLaDA generate.py generate() with cfg_scale=0 and no end-think / EOS logit edits. Also returns, for each
    generated position, the global step (0..steps-1) at which it was unmasked."""
    b, lp = prompt.shape
    x = torch.full((b, lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :lp] = prompt.clone()
    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, torch.ones((b, gen_length), dtype=attention_mask.dtype,
                                                               device=model.device)], dim=-1)
    unmask_step = torch.full((b, gen_length), -1, dtype=torch.long, device=model.device)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    for num_block in range(num_blocks):
        block_end = lp + (num_block + 1) * block_length
        block_mask_index = x[:, lp + num_block * block_length:block_end] == mask_id
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)
        for i in range(steps_per_block):
            mask_index = x == mask_id
            logits = model(x, attention_mask=attention_mask).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)
            x0_p[:, block_end:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=int(num_transfer_tokens[j, i]))
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
            unmask_step[transfer_index[:, lp:]] = num_block * steps_per_block + i
    return x, unmask_step


# --- judge ------------------------------------------------------------------------------------------------

class DiffusionJudge:
    def __init__(self, cfg: JudgeConfig, template_version: str = TEMPLATE_VERSION, seed: int = 0,
                 device: str | None = None, batch_size: int = 8):
        self.id, self.cfg, self.version, self.seed, self.batch_size = cfg.id, cfg, template_version, seed, batch_size
        self.device = device or default_device()
        kw = {"revision": cfg.revision, "trust_remote_code": cfg.trust_remote_code}
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_repo, **kw)
        self.spec = diffusion_spec(AutoConfig.from_pretrained(cfg.hf_repo, **kw), self.tokenizer)
        # Both upstream READMEs load with AutoModel.from_pretrained(..., trust_remote_code=True).
        self.model = AutoModel.from_pretrained(cfg.hf_repo, torch_dtype=getattr(torch, cfg.dtype), **kw
                                               ).to(self.device).eval()
        self.labels = label_token_ids(self.tokenizer)
        self.pad_id = self.tokenizer.pad_token_id
        assert self.pad_id != self.spec.mask_id  # LLaDA generate.py: padding must not be the mask token
        tail = cfg.gen_length if cfg.readout is ReadoutMode.DENOISE else 1 + len(self.spec.end_ids)
        self.max_prompt = min(cfg.max_len, self.spec.context_len - tail)

    def judge(self, batch: list[JudgeInput]) -> list[Verdict]:
        torch.manual_seed(self.seed)
        ids = [build_prompt_ids(self.tokenizer, inp, self.version) for inp in batch]
        out: list[Verdict | None] = [None] * len(batch)
        fits = {}
        for i, x in enumerate(ids):
            if len(x) > self.max_prompt:
                out[i] = skipped_verdict(self.id, batch[i], self.cfg.readout, len(x), self.max_prompt)
            else:
                fits[i] = len(x)
        run = self._verdict_prob if self.cfg.readout is ReadoutMode.VERDICT_PROB else self._denoise
        for chunk in length_batches(fits, self.batch_size):
            for i, v in zip(chunk, run([batch[i] for i in chunk], [ids[i] for i in chunk])):
                out[i] = v
        return out  # type: ignore[return-value]

    @torch.no_grad()
    def _forward(self, ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        ids, attn = ids.to(self.device), attn.to(self.device)
        if self.spec.kind == "llada":
            # LLaDA modeling_llada.py accepts a [B, N] attention_mask (added upstream 2025-10-21) and turns pads
            # into an additive bias; attention is bidirectional.
            return self.model(ids, attention_mask=attn).logits
        mask, tok_idx = dream_attention(attn)
        return self.model(ids, attention_mask=mask, position_ids=tok_idx, use_cache=False).logits

    def _verdict_prob(self, inputs: list[JudgeInput], prompts: list[list[int]]) -> list[Verdict]:
        # One forward pass with only the slot masked. LLaDA paper App. B.5 / get_log_likelihood.py: for a
        # single-token answer one Monte Carlo sample (mask that token) gives its likelihood.
        ids, attn, slot = build_slot_batch(prompts, self.spec, self.pad_id)
        logits = self._forward(ids, attn)[:, slot - self.spec.logit_shift].float()
        logp = torch.log_softmax(logits, dim=-1).cpu()
        verdicts = []
        for r, (inp, p) in enumerate(zip(inputs, prompts)):
            top = self.tokenizer.decode([int(logp[r].argmax())])
            verdicts.append(prob_verdict(self.id, inp, float(logp[r, self.labels[0]]),
                                         float(logp[r, self.labels[1]]), top, len(p), slot_masked=True))
        return verdicts

    @torch.no_grad()
    def _denoise(self, inputs: list[JudgeInput], prompts: list[list[int]]) -> list[Verdict]:
        cfg, s = self.cfg, self.cfg.sampler
        ids, attn = left_pad(prompts, self.pad_id)
        ids, attn = ids.to(self.device), attn.to(self.device)
        lp = ids.shape[1]
        if self.spec.kind == "llada":
            x, steps_at = llada_generate(
                self.model, ids, attn, steps=cfg.steps, gen_length=cfg.gen_length,
                block_length=s.block_length or cfg.gen_length, temperature=s.temperature,
                remasking=s.alg or "low_confidence", mask_id=self.spec.mask_id)
        else:
            x, steps_at = self._dream_generate(ids, attn)
        gens, steps_at = x[:, lp:].cpu(), steps_at.cpu()
        return [denoise_verdict(self.tokenizer, self.cfg, inp, gens[r].tolist(), steps_at[r].tolist(), len(p))
                for r, (inp, p) in enumerate(zip(inputs, prompts))]

    def _dream_generate(self, ids: torch.Tensor, attn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Dream generation_utils.py diffusion_generate; generation_tokens_hook_func(step, x, logits) is called once
        # with step=None after padding with masks, then after every step i, which lets us log when each
        # position is unmasked. Sampler args follow the README example (alg="entropy", alg_temp=0.).
        cfg, s = self.cfg, self.cfg.sampler
        state: dict[str, torch.Tensor] = {}

        def hook(step, x, logits):
            masked = x == self.spec.mask_id
            if step is None:
                state["at"] = torch.full_like(x, -1)
            else:
                state["at"][state["masked"] & ~masked] = step
            state["masked"] = masked
            return x

        out = self.model.diffusion_generate(
            ids, attention_mask=attn, max_new_tokens=cfg.gen_length, steps=cfg.steps, temperature=s.temperature,
            top_p=s.top_p, alg=s.alg or "entropy", alg_temp=s.alg_temp, output_history=False,
            return_dict_in_generate=True, generation_tokens_hook_func=hook)
        return out.sequences, state["at"][:, ids.shape[1]:]


def denoise_verdict(tokenizer: Any, cfg: JudgeConfig, inp: JudgeInput, gen: list[int], steps_at: list[int],
                    n_prompt: int) -> Verdict:
    """Parse the denoised answer and note which generated token carries the verdict word and the step it was
    unmasked at (for verdict-first vs verdict-last analysis)."""
    text = tokenizer.decode(gen, skip_special_tokens=True)
    label = parse_label(text)
    extra: dict[str, Any] = {"generated": text, "unmask_steps": steps_at, "steps": cfg.steps,
                             "gen_length": cfg.gen_length, "n_prompt_tokens": n_prompt}
    if label is not VerdictLabel.UNPARSEABLE:
        start = LABEL_RE.search(text).start()  # type: ignore[union-attr]
        k = next(k for k in range(len(gen)) if len(tokenizer.decode(gen[:k + 1], skip_special_tokens=True)) > start)
        extra.update(verdict_token_index=k, verdict_unmask_step=steps_at[k],
                     n_unmasked_before=sum(0 <= t < steps_at[k] for t in steps_at))
    return Verdict(judge_id=cfg.id, item_id=inp.item.id, responder=inp.response.responder, view=inp.view,
                   p_correct=None, label=label, raw_output=text, readout=ReadoutMode.DENOISE, extra=extra)
