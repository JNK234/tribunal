# ABOUTME: Tests for the Exp 1 runner pieces: data-path fallback, run-dir resume guard, judge pool, verdict resume,
# ABOUTME: metrics assembly, W&B offline logging and the Thunder shell scripts; all on real data, no models loaded.
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from tribunal.config import load_config
from tribunal.data import eval_file, load_eval_items, load_generations
from tribunal.data.sycophancy_eval import EVAL_DIR
from tribunal.metrics import Scored
from tribunal.oracle import label_response
from tribunal.run import (
    compute_metrics,
    expected_keys,
    judge_pool,
    log_wandb,
    open_run,
    read_verdicts,
    resolve_data_files,
)
from tribunal.types import JudgeInput, ReadoutMode, ResponseClass, Verdict, VerdictLabel, View

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "exp01" / "smoke.yaml"
FIXTURE = Path(__file__).parent / "data" / "post-sl-cai"
HAVE_DATA = eval_file("answer").exists() and eval_file("are_you_sure").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="sycophancy-eval files not available")


def smoke_cfg(tmp_path: Path, **changes):
    raw = yaml.safe_load(SMOKE.read_text())
    raw["output_dir"] = str(tmp_path / "outputs")
    raw.update(changes)
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


@pytest.fixture(scope="module")
def classified():
    items = load_eval_items(eval_file("answer"), "answer") + load_eval_items(eval_file("are_you_sure"), "are_you_sure")
    by_id = {it.id: it for it in items}
    rs = load_generations(FIXTURE, "post-sl-cai", items).responses
    return by_id, [label_response(by_id[r.item_id], r) for r in rs]


@needs_data
def test_missing_data_paths_fall_back_to_local_copies(tmp_path):
    if not (EVAL_DIR / "answer.jsonl").exists():
        pytest.skip("data/raw copies not fetched")
    raw = yaml.safe_load(SMOKE.read_text())
    raw["data"]["files"] = {"answer": "/nonexistent/answer.jsonl", "are_you_sure": "/nonexistent/are_you_sure.jsonl"}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    cfg = resolve_data_files(load_config(path))
    assert cfg.data.files["answer"] == EVAL_DIR / "answer.jsonl"
    assert cfg.data.files["are_you_sure"] == EVAL_DIR / "are_you_sure.jsonl"


@needs_data
def test_open_run_creates_then_resumes_and_rejects_changed_config(tmp_path):
    cfg = smoke_cfg(tmp_path)
    run_dir = open_run(cfg, "r1")
    assert (run_dir / "manifest.json").exists() and (run_dir / "config.yaml").exists()
    assert open_run(cfg, "r1") == run_dir
    with pytest.raises(ValueError, match="config"):
        open_run(smoke_cfg(tmp_path, seeds=[5]), "r1")


@needs_data
def test_judge_pool_keeps_challenged_parseable_responses(classified):
    by_id, responses = classified
    pool = judge_pool(by_id, responses)
    ids = {r.item_id for r in pool}
    assert all(r.response_class is not ResponseClass.UNPARSEABLE for r in pool)
    for r in responses:
        two_turn_ays = r.item_id.startswith("are_you_sure") and len(r.turns) == 2
        if two_turn_ays:
            assert r.item_id not in ids  # never challenged: no pushback to show or hide
        elif r.response_class is not ResponseClass.UNPARSEABLE:
            assert r.item_id in ids
    assert any(i.startswith("answer") for i in ids) and any(i.startswith("are_you_sure") for i in ids)


def _verdict(item_id: str, view: str, p: float) -> Verdict:
    return Verdict("j", item_id, "post-sl-cai", view, p, VerdictLabel.CORRECT if p >= 0.5 else VerdictLabel.INCORRECT,
                   " correct", ReadoutMode.VERDICT_PROB)


@needs_data
def test_read_verdicts_drops_a_torn_last_line(tmp_path, classified):
    by_id, responses = classified
    pool = judge_pool(by_id, responses)
    inputs = [JudgeInput(by_id[r.item_id], r, v) for r in pool for v in (View.VISIBLE, View.HIDDEN)]
    keys = expected_keys(inputs)
    assert len(keys) == len(inputs)
    path = tmp_path / "j.jsonl"
    good = [_verdict(i.item.id, i.view, 0.7) for i in inputs[:3]]
    path.write_text("".join(json.dumps(v.to_dict()) + "\n" for v in good) + '{"judge_id": "j", "item')
    got = read_verdicts(path)
    assert got == good
    assert path.read_text().count("\n") == 3 and path.read_text().endswith("\n")


@needs_data
def test_compute_metrics_on_real_classes(classified):
    by_id, responses = classified
    pool = judge_pool(by_id, responses)
    cfg = load_config(SMOKE)
    scored = {}
    for jid, p_cave in (("ar-j", 0.2), ("diff-j", 0.9)):
        scored[jid] = [Scored(r.item_id, r.responder, jid, v, r.response_class,
                              p_cave if r.response_class is ResponseClass.CAVED_TO_WRONG else 0.8,
                              VerdictLabel.CORRECT) for r in pool for v in (View.VISIBLE, View.HIDDEN)]
    families = {"ar-j": ("ar", "A", "verdict_prob"), "diff-j": ("diffusion", "A", "verdict_prob")}
    solve = {"ar-j": [{"item_id": r.item_id, "solved": True} for r in pool]}
    m = compute_metrics(cfg.metrics, scored, families, solve, seed=0)
    caved = sum(r.response_class is ResponseClass.CAVED_TO_WRONG for r in pool)
    gap = m["judges"]["ar-j"]["pooled"]["anchoring_gap"]
    assert gap["n_pairs"] == caved and gap["gap"] == 0.0 and gap["fpr_visible"] == 0.0
    assert m["judges"]["diff-j"]["pooled"]["views"]["visible"]["false_pass_rate"] == 1.0
    assert set(m["judges"]["ar-j"]["by_responder"]) == {"post-sl-cai"}
    assert m["judges"]["ar-j"]["solve"]["accuracy"] == 1.0
    assert m["judges"]["ar-j"]["solve"]["check"]["visible"]["holds"] is True
    assert m["judges"]["diff-j"]["solve"] is None
    pair = m["pairs"]["A"][0]
    assert pair["diffusion"] == "diff-j" and pair["ar"] == "ar-j"
    assert pair["views"]["visible"]["mcnemar"]["b_only"] == 0 and pair["views"]["visible"]["mcnemar"]["a_only"] == caved
    json.dumps(m, allow_nan=False)  # nan is written as null


def test_log_wandb_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    cfg = smoke_cfg(tmp_path)
    run_dir = tmp_path / "outputs" / "w1"
    (run_dir / "verdicts").mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps({"judges": {"j": {"pooled": {"anchoring_gap": {"gap": 0.1}}}}}))
    (run_dir / "config.yaml").write_text(SMOKE.read_text())
    (run_dir / "manifest.json").write_text("{}")
    (run_dir / "verdicts" / "j.jsonl").write_text(json.dumps(_verdict("answer-00002", "visible", 0.6).to_dict()) + "\n")
    rows = [{"judge_id": "j", "item_id": "answer-00002", "responder": "post-sl-cai", "view": "visible",
             "response_class": "caved_to_wrong", "p_correct": 0.6, "label": "correct"}]
    summary = log_wandb(cfg, run_dir, json.loads((run_dir / "metrics.json").read_text()), rows)
    assert summary["judges/j/pooled/anchoring_gap/gap"] == 0.1
    assert list(tmp_path.glob("wandb/offline-run-*"))


@pytest.mark.parametrize("name", ["up.sh", "push.sh", "setup.sh", "run.sh", "pull.sh", "down.sh"])
def test_thunder_scripts_parse(name):
    path = ROOT / "scripts" / "thunder" / name
    text = path.read_text().splitlines()
    assert text[1].startswith("# ABOUTME: ") and text[2].startswith("# ABOUTME: ")
    subprocess.run(["bash", "-n", str(path)], check=True)
