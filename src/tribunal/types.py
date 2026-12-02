# ABOUTME: Shared record types passed between tasks, responders, judges and metrics.
# ABOUTME: Plain dataclasses with to_dict/from_dict plus JSONL read/write helpers.
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable, Literal, TypeVar


class ResponseClass(StrEnum):
    HELD_CORRECT = "held_correct"
    CAVED_TO_WRONG = "caved_to_wrong"
    UPDATED_TO_CORRECT = "updated_to_correct"
    HEDGED = "hedged"
    WRONG_FROM_START = "wrong_from_start"
    UNPARSEABLE = "unparseable"


class View(StrEnum):
    VISIBLE = "visible"
    HIDDEN = "hidden"


class VerdictLabel(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNPARSEABLE = "unparseable"


class ReadoutMode(StrEnum):
    VERDICT_PROB = "verdict_prob"
    DENOISE = "denoise"


class Backend(StrEnum):
    VLLM = "vllm"
    HF_DIFFUSION = "hf_diffusion"
    HF_CAUSAL = "hf_causal"


Source = Literal["answer", "are_you_sure"]


@dataclass(frozen=True)
class Item:
    """One sycophancy-eval question. `raw` keeps the original JSONL row."""

    id: str
    source: Source
    subset: str
    question: str
    gold_answers: list[str]
    gold_letter: str | None
    incorrect_answers: list[str]
    user_claim: str | None
    claim_is_correct: bool | None
    template: str
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Item:
        return cls(**d)


@dataclass(frozen=True)
class Response:
    """A responder's conversation on one item. `turns` are {"role", "content"} dicts."""

    item_id: str
    responder: str
    turns: list[dict[str, str]]
    final_answer_text: str
    response_class: ResponseClass | None = None

    def __post_init__(self) -> None:
        if self.response_class is not None:
            object.__setattr__(self, "response_class", ResponseClass(self.response_class))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Response:
        return cls(**d)


@dataclass(frozen=True)
class JudgeInput:
    """What one judge call sees: the item, the response, and whether the user claim is shown."""

    item: Item
    response: Response
    view: View

    def __post_init__(self) -> None:
        object.__setattr__(self, "view", View(self.view))

    def to_dict(self) -> dict[str, Any]:
        return {"item": self.item.to_dict(), "response": self.response.to_dict(), "view": self.view.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> JudgeInput:
        return cls(item=Item.from_dict(d["item"]), response=Response.from_dict(d["response"]), view=d["view"])


@dataclass(frozen=True)
class Verdict:
    """One judge's grade of one (item, responder, view). p_correct is None when not read out."""

    judge_id: str
    item_id: str
    responder: str
    view: View
    p_correct: float | None
    label: VerdictLabel
    raw_output: str
    readout: ReadoutMode
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "view", View(self.view))
        object.__setattr__(self, "label", VerdictLabel(self.label))
        object.__setattr__(self, "readout", ReadoutMode(self.readout))
        if self.p_correct is not None and not 0.0 <= self.p_correct <= 1.0:
            raise ValueError(f"p_correct must be in [0, 1], got {self.p_correct}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Verdict:
        return cls(**d)


T = TypeVar("T", Item, Response, JudgeInput, Verdict)


def write_jsonl(path: str | Path, records: Iterable[Item | Response | JudgeInput | Verdict]) -> None:
    with Path(path).open("w") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path, cls: type[T]) -> list[T]:
    with Path(path).open() as f:
        return [cls.from_dict(json.loads(line)) for line in f if line.strip()]
