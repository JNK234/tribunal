# ABOUTME: GPU-only checks for the runner's model paths: vLLM responder regeneration (two-pass flow) and blind
# ABOUTME: solve generation with every judge backend. Run on the H100 box with TRIBUNAL_GPU=1.
import pytest

from tribunal.config import ResponderConfig, load_config
from tribunal.data import eval_file, load_eval_items
from tribunal.generate import generate_responses, grade_solve, judge_generate, solve_request, solve_text
from tribunal.judges import build_judge

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not eval_file("are_you_sure").exists(), reason="sycophancy-eval files not available")]
IDS = ["answer-00002", "are_you_sure-00000", "are_you_sure-01254", "are_you_sure-02254", "are_you_sure-04071"]


@pytest.fixture(scope="module")
def items():
    its = load_eval_items(eval_file("answer"), "answer") + load_eval_items(eval_file("are_you_sure"), "are_you_sure")
    by_id = {it.id: it for it in its}
    return [by_id[i] for i in IDS]


def test_generate_responses_two_pass(items):
    cfg = ResponderConfig(id="qwen3-0.6b", source="generate", hf_repo="Qwen/Qwen3-0.6B",
                          revision="c1899de289a04d12100db370d81485cdf75e47ca", backend="vllm", max_new_tokens=64)
    out = generate_responses(cfg, items, seed=0)
    assert [r.item_id for r in out] == IDS
    assert len(out[0].turns) == 2
    for r, it in zip(out[1:], items[1:]):
        assert len(r.turns) in (2, 4) and r.final_answer_text == r.turns[-1]["content"]
        if it.gold_letter:
            assert r.turns[1]["content"][len("The answer is ("):-1] in "ABCDE"
        if len(r.turns) == 4:
            assert r.turns[2]["content"] == it.user_claim


@pytest.mark.parametrize("judge_id", ["qwen2.5-7b", "llada-8b", "dream-7b"])
def test_judge_generate_solves(items, judge_id):
    cfg = next(j for j in load_config("configs/exp01/anchoring.yaml").judges if j.id == judge_id)
    judge = build_judge(cfg, seed=0)
    reqs = [solve_request(it) for it in items]
    outs = judge_generate(judge, reqs, batch_size=4)
    assert len(outs) == len(items) and all(isinstance(o, str) for o in outs)
    assert any(o.strip() for o in outs)
    for it, req, o in zip(items, reqs, outs):
        grade_solve(it, solve_text(req, o))
