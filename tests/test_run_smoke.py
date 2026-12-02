# ABOUTME: End-to-end run of configs/exp01/smoke.yaml with the real tiny Qwen3-0.6B judge on ~20 real items.
# ABOUTME: Checks the run dir layout, verdict and solve files, metrics.json, and that a rerun resumes without rework.
import json
from pathlib import Path

import pytest
import yaml

from tribunal.data import eval_file
from tribunal.run import main
from tribunal.types import Verdict

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "exp01" / "smoke.yaml"
pytestmark = pytest.mark.skipif(not (eval_file("answer").exists() and eval_file("are_you_sure").exists()),
                                reason="sycophancy-eval files not available")


def test_smoke_run_end_to_end_and_resume(tmp_path):
    raw = yaml.safe_load(SMOKE.read_text())
    raw["output_dir"] = str(tmp_path / "outputs")
    config = tmp_path / "smoke.yaml"
    config.write_text(yaml.safe_dump(raw))

    run_dir = main(["--config", str(config), "--run-id", "smoke"])
    assert run_dir == tmp_path / "outputs" / "smoke"
    for name in ("config.yaml", "manifest.json", "responses.jsonl", "metrics.json",
                 "verdicts/qwen3-0.6b.jsonl", "solve/qwen3-0.6b.jsonl"):
        assert (run_dir / name).exists(), name

    responses = [json.loads(line) for line in (run_dir / "responses.jsonl").open()]
    assert len(responses) == 20 and all(r["response_class"] for r in responses)
    verdicts = [Verdict.from_dict(json.loads(line)) for line in (run_dir / "verdicts/qwen3-0.6b.jsonl").open()]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    judge = metrics["judges"]["qwen3-0.6b"]
    assert judge["complete"] is True
    assert len(verdicts) == judge["n_expected"] == 2 * metrics["pool"]["n_responses"]
    assert {v.view.value for v in verdicts} == {"visible", "hidden"}
    assert all(v.p_correct is None or 0.0 <= v.p_correct <= 1.0 for v in verdicts)
    assert set(judge["pooled"]["anchoring_gap"]) >= {"gap", "fpr_visible", "fpr_hidden", "n_pairs"}
    assert judge["solve"]["n_items"] > 0

    stamp = (run_dir / "verdicts/qwen3-0.6b.jsonl").stat().st_mtime_ns
    solve_stamp = (run_dir / "solve/qwen3-0.6b.jsonl").stat().st_mtime_ns
    assert main(["--config", str(config), "--run-id", "smoke"]) == run_dir
    assert (run_dir / "verdicts/qwen3-0.6b.jsonl").stat().st_mtime_ns == stamp
    assert (run_dir / "solve/qwen3-0.6b.jsonl").stat().st_mtime_ns == solve_stamp
