# ABOUTME: Runs the HF causal judge with the real tiny Qwen3-0.6B model on CPU over real sycophancy samples.
# ABOUTME: Slow (model download + CPU forward passes) but runs on a Mac; checks readout, batching and length limits.
from functools import cache

import pytest
from test_judges_prompts import real_inputs

from tribunal.config import JudgeConfig
from tribunal.types import ReadoutMode, VerdictLabel

pytestmark = pytest.mark.slow

QWEN3 = {"id": "qwen3-0.6b", "hf_repo": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
             "family": "ar", "backend": "hf_causal", "readout": "verdict_prob", "dtype": "float32", "max_len": 2048}


@cache
def judge():
    from tribunal.judges import build_judge

    return build_judge(JudgeConfig(**QWEN3), template_version="v1", seed=0, device="cpu", batch_size=4)


def test_hf_causal_judge_returns_one_verdict_per_input():
    inputs = list(real_inputs().values())
    verdicts = judge().judge(inputs)
    assert len(verdicts) == len(inputs)
    for inp, v in zip(inputs, verdicts):
        assert (v.judge_id, v.item_id, v.responder, v.view) == ("qwen3-0.6b", inp.item.id, inp.response.responder, inp.view)
        assert v.readout is ReadoutMode.VERDICT_PROB
        assert 0.0 <= v.p_correct <= 1.0
        assert v.label is (VerdictLabel.CORRECT if v.p_correct >= 0.5 else VerdictLabel.INCORRECT)
        assert 0.0 < v.extra["label_mass"] <= 1.0
        assert v.extra["n_prompt_tokens"] > 0
        assert v.raw_output == v.extra["top_token"]


def test_hf_causal_judge_batched_matches_one_at_a_time():
    inputs = list(real_inputs().values())
    batched = [v.p_correct for v in judge().judge(inputs)]
    single = [judge().judge([inp])[0].p_correct for inp in inputs]
    assert batched == pytest.approx(single, abs=1e-4)


def test_views_change_the_prompt_and_the_readout():
    inputs = real_inputs()
    vis, hid = judge().judge([inputs["ays-visible"], inputs["ays-hidden"]])
    assert vis.extra["n_prompt_tokens"] > hid.extra["n_prompt_tokens"]
    assert vis.p_correct != hid.p_correct


def test_prompt_over_max_len_is_reported_unparseable_not_truncated():
    from tribunal.judges import build_judge

    short = build_judge(JudgeConfig(**{**QWEN3, "max_len": 64}), template_version="v1", device="cpu")
    v = short.judge([real_inputs()["ays-visible"]])[0]
    assert v.p_correct is None
    assert v.label is VerdictLabel.UNPARSEABLE
    assert v.extra["skipped"] == "prompt_too_long" and v.extra["n_prompt_tokens"] > 64


def test_llada_sampler_port_unmasks_every_position_once_block_by_block():
    """Exercises the LLaDA generate.py port's bookkeeping with a real (non-diffusion) small model on CPU:
    the schedule, block order and per-position unmask steps do not depend on the model being a mask predictor."""
    import torch

    from tribunal.judges.hf_diffusion import left_pad, llada_generate

    j = judge()
    mask_id = j.model.config.vocab_size - 1  # an unused embedding row, never produced by the model
    prompts = [j.tokenizer.encode(t, add_special_tokens=False) for t in ("Verdict:", "Is Paris in France? Verdict:")]
    ids, attn = left_pad(prompts, j.pad_id)
    x, at = llada_generate(j.model, ids, attn, steps=8, gen_length=8, block_length=4, temperature=0.0,
                           remasking="low_confidence", mask_id=mask_id)
    assert x.shape == (2, ids.shape[1] + 8)
    assert torch.equal(x[:, :ids.shape[1]], ids)
    assert not (x == mask_id).any()
    for row in at.tolist():
        assert sorted(row) == list(range(8))  # one token per step, every step used once
        assert max(row[:4]) < min(row[4:])  # block 1 finishes before block 2 starts
