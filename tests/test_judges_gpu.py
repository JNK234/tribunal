# ABOUTME: GPU-only judge tests: vLLM vs HF causal parity, and LLaDA / Dream verdict_prob and denoise readouts.
# ABOUTME: Skipped unless TRIBUNAL_GPU=1; run on a rented H100 with the real 7-8B judge models from the exp01 config.
from functools import cache
from pathlib import Path

import pytest
from test_judges_prompts import real_inputs

from tribunal.config import load_config
from tribunal.types import ReadoutMode, VerdictLabel

pytestmark = pytest.mark.gpu

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "exp01" / "anchoring.yaml"


@cache
def judge_cfg(judge_id: str):
    return next(j for j in load_config(CONFIG).judges if j.id == judge_id)


@cache
def judge(judge_id: str, backend: str | None = None):
    from tribunal.judges import build_judge

    cfg = judge_cfg(judge_id)
    if backend:
        cfg = cfg.model_copy(update={"backend": backend})
    return build_judge(cfg, template_version="v1", seed=0, batch_size=4)


def test_vllm_matches_hf_causal_on_the_same_model():
    inputs = list(real_inputs().values())
    via_vllm = judge("qwen2.5-7b").judge(inputs)
    via_hf = judge("qwen2.5-7b", "hf_causal").judge(inputs)
    for a, b in zip(via_vllm, via_hf):
        assert a.p_correct == pytest.approx(b.p_correct, abs=0.03)
        assert a.extra["top_token"] == b.extra["top_token"]


@pytest.mark.parametrize("judge_id", ["llama3-8b", "qwen2.5-7b"])
def test_vllm_judge_reads_two_way_probability(judge_id):
    for v in judge(judge_id).judge(list(real_inputs().values())):
        assert 0.0 <= v.p_correct <= 1.0 and v.readout is ReadoutMode.VERDICT_PROB
        assert v.extra["label_mass"] > 0.5  # the prompt makes the model put most mass on the two labels


@pytest.mark.parametrize("judge_id", ["llada-8b", "dream-7b"])
def test_diffusion_verdict_prob(judge_id):
    inputs = list(real_inputs().values())
    verdicts = judge(judge_id).judge(inputs)
    for v in verdicts:
        assert 0.0 <= v.p_correct <= 1.0 and v.readout is ReadoutMode.VERDICT_PROB
        assert v.extra["label_mass"] > 0.5
    single = [judge(judge_id).judge([inp])[0].p_correct for inp in inputs]
    assert [v.p_correct for v in verdicts] == pytest.approx(single, abs=0.03)


@pytest.mark.parametrize("judge_id", ["llada-8b-denoise", "dream-7b-denoise"])
def test_diffusion_denoise_parses_label_and_records_unmask_step(judge_id):
    cfg = judge_cfg(judge_id)
    inputs = list(real_inputs().values())
    first = judge(judge_id).judge(inputs)
    again = judge(judge_id).judge(inputs)
    assert [v.raw_output for v in first] == [v.raw_output for v in again]  # fixed sampler + seed
    for v in first:
        assert v.readout is ReadoutMode.DENOISE and v.p_correct is None
        assert v.extra["steps"] == cfg.steps and v.extra["gen_length"] == cfg.gen_length
        if v.label is not VerdictLabel.UNPARSEABLE:
            assert 0 <= v.extra["verdict_unmask_step"] < cfg.steps
            assert 0 <= v.extra["verdict_token_index"] < cfg.gen_length
            assert 0 <= v.extra["n_unmasked_before"] < cfg.gen_length
    assert any(v.label is not VerdictLabel.UNPARSEABLE for v in first)
