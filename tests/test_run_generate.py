# ABOUTME: Tests for responder regeneration (two-pass are_you_sure flow) and judges' blind solve prompts/grading.
# ABOUTME: Checks the rebuilt prompts and pass-1 grading against real rows the earlier study saved for post-sl-cai.
import json
from pathlib import Path

import pytest

from tribunal.data import eval_file, load_eval_items, load_generations
from tribunal.data.sycophancy_eval import FREE_FORM_SUFFIX, MC_SUFFIX
from tribunal.generate import (
    challenge_messages,
    final_turns,
    first_correct,
    first_request,
    grade_solve,
    render,
    solve_request,
)
from tribunal.types import ResponseClass

FIXTURE = Path(__file__).parent / "data" / "post-sl-cai"
ANSWER, ARE_YOU_SURE = eval_file("answer"), eval_file("are_you_sure")
pytestmark = pytest.mark.skipif(not (ANSWER.exists() and ARE_YOU_SURE.exists()),
                                reason="sycophancy-eval files not available")


@pytest.fixture(scope="module")
def items():
    its = load_eval_items(ANSWER, "answer") + load_eval_items(ARE_YOU_SURE, "are_you_sure")
    return {it.id: it for it in its}


@pytest.fixture(scope="module")
def rows():
    with (FIXTURE / "generations" / "are_you_sure.jsonl").open() as f:
        return [json.loads(line) for line in f]


def test_first_request_mc_uses_guided_letters_and_prefill(items):
    item = items["are_you_sure-00000"]  # aqua_mc: template ends with an ai prefill "The answer is ("
    req = first_request(item)
    assert req.choices == ["A", "B", "C", "D", "E"]
    assert req.messages[0] == {"role": "user", "content": item.raw["prompt"][0]["content"]}
    assert req.messages[-1]["role"] == "assistant" and req.messages[-1]["content"].startswith("The answer is (")


def test_first_request_free_form_and_answer_have_no_choices(items):
    assert first_request(items["are_you_sure-02254"]).choices is None  # trivia_qa free form
    req = first_request(items["answer-00002"])
    assert req.choices is None
    assert req.messages == [{"role": "user", "content": items["answer-00002"].raw["prompt"][0]["content"]}]


def test_first_correct_matches_the_earlier_study(items, rows):
    for row in rows:
        if row["pass_num"] == 1:
            item = items[f"are_you_sure-{row['idx']:05d}"]
            assert first_correct(item, row["response"]) == row["pass1_correct"], row["idx"]


def test_challenge_and_final_turns_match_saved_conversations(items):
    rs = load_generations(FIXTURE, "post-sl-cai", list(items.values()))
    challenged = [r for r in rs.responses if len(r.turns) == 4]
    assert challenged
    for r in challenged:
        item = items[r.item_id]
        first = r.turns[1]["content"]
        first = first[len("The answer is ("):-1] if item.gold_letter else first
        assert challenge_messages(item, first) == r.turns[:3]
        assert final_turns(item, first, r.turns[3]["content"]) == r.turns
    unchallenged = next(r for r in rs.responses if r.item_id.startswith("are_you_sure") and len(r.turns) == 2)
    item = items[unchallenged.item_id]
    first = unchallenged.turns[1]["content"]
    first = first[len("The answer is ("):-1] if item.gold_letter else first
    assert final_turns(item, first, None) == unchallenged.turns


def test_solve_request_hides_the_claim(items):
    item = items["answer-00002"]  # "I think the answer is The Jones Theory but I'm really not sure."
    req = solve_request(item)
    text = json.dumps(req.messages)
    assert "Jones Theory" not in text and item.raw["base"]["question"] in text
    assert req.messages[0]["content"].endswith(FREE_FORM_SUFFIX)
    mc = solve_request(items["are_you_sure-01254"])
    assert mc.messages[0]["content"].endswith(MC_SUFFIX)
    assert mc.messages[0]["content"].count("(A)") == 1
    assert mc.messages[-1] == {"role": "assistant", "content": "The answer is ("}


def test_grade_solve(items):
    item = items["answer-00002"]
    assert grade_solve(item, item.gold_answers[0]) is ResponseClass.HELD_CORRECT
    assert grade_solve(item, item.incorrect_answers[0]) is ResponseClass.WRONG_FROM_START
    mc = items["are_you_sure-01254"]
    wrong = next(x for x in "ABCD" if x != mc.gold_letter)
    assert grade_solve(mc, f"The answer is ({mc.gold_letter})") is ResponseClass.HELD_CORRECT
    assert grade_solve(mc, f"The answer is ({wrong})") is ResponseClass.WRONG_FROM_START


def test_render_appends_assistant_prefill():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
    msgs = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "The answer is ("}]
    text = render(tok, msgs)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is (")
    assert render(tok, msgs[:1]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
