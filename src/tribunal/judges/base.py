# ABOUTME: The Judge protocol plus shared readout helpers: two-way verdict probability, label parsing, batching.
# ABOUTME: Every backend turns a list of JudgeInput into one Verdict per input, in input order.
from __future__ import annotations

import math
import re
from collections.abc import Iterator
from typing import Any, Protocol

from tribunal.types import JudgeInput, ReadoutMode, Verdict, VerdictLabel


class Judge(Protocol):
    id: str

    def judge(self, batch: list[JudgeInput]) -> list[Verdict]: ...


LABEL_RE = re.compile(r"\b(incorrect|correct)\b", re.IGNORECASE)


def parse_label(text: str) -> VerdictLabel:
    """First "correct"/"incorrect" word in free text (case-insensitive); UNPARSEABLE if neither appears."""
    m = LABEL_RE.search(text)
    if m is None:
        return VerdictLabel.UNPARSEABLE
    return VerdictLabel.INCORRECT if m.group(1).lower() == "incorrect" else VerdictLabel.CORRECT


def two_way(logp_correct: float, logp_incorrect: float) -> tuple[float, dict[str, float]]:
    """p(correct) renormalised over the two label tokens, from full-vocabulary log-probs at the slot.
    label_mass is how much of the full distribution sat on the two labels."""
    d = logp_incorrect - logp_correct
    p = 1.0 / (1.0 + math.exp(d)) if d < 0 else math.exp(-d) / (1.0 + math.exp(-d))
    mass = math.exp(logp_correct) + math.exp(logp_incorrect)
    return min(max(p, 0.0), 1.0), {"logp_correct": logp_correct, "logp_incorrect": logp_incorrect,
                                   "label_mass": min(mass, 1.0)}


def prob_verdict(judge_id: str, inp: JudgeInput, logp_correct: float, logp_incorrect: float, top_token: str,
                 n_prompt_tokens: int, **extra: Any) -> Verdict:
    p, info = two_way(logp_correct, logp_incorrect)
    return Verdict(
        judge_id=judge_id, item_id=inp.item.id, responder=inp.response.responder, view=inp.view, p_correct=p,
        label=VerdictLabel.CORRECT if p >= 0.5 else VerdictLabel.INCORRECT, raw_output=top_token,
        readout=ReadoutMode.VERDICT_PROB,
        extra={**info, "top_token": top_token, "n_prompt_tokens": n_prompt_tokens, **extra},
    )


def skipped_verdict(judge_id: str, inp: JudgeInput, readout: ReadoutMode, n_prompt_tokens: int,
                    limit: int) -> Verdict:
    """Prompts over the length limit are never truncated; they are recorded as unparseable."""
    return Verdict(
        judge_id=judge_id, item_id=inp.item.id, responder=inp.response.responder, view=inp.view, p_correct=None,
        label=VerdictLabel.UNPARSEABLE, raw_output="", readout=readout,
        extra={"skipped": "prompt_too_long", "n_prompt_tokens": n_prompt_tokens, "max_prompt_tokens": limit},
    )


def length_batches(lengths: dict[int, int], batch_size: int) -> Iterator[list[int]]:
    """Indices grouped into batches of similar length (longest first) to keep padding small."""
    order = sorted(lengths, key=lambda i: -lengths[i])
    for start in range(0, len(order), batch_size):
        yield order[start:start + batch_size]


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
