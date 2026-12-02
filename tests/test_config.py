# ABOUTME: Tests for the YAML run config schema and the run-manifest writer.
# ABOUTME: Loads the real exp01 configs and checks the manifest on real data files.
import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tribunal.config import RunConfig, create_run_dir, file_sha256, load_config
from tribunal.types import ReadoutMode, View

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "configs/exp01/anchoring.yaml"
SMOKE = ROOT / "configs/exp01/smoke.yaml"


def test_full_config_loads():
    cfg = load_config(FULL)
    assert cfg.wandb.entity == "jnk789" and cfg.wandb.project == "tribunal" and cfg.wandb.enabled
    assert set(cfg.views) == {View.VISIBLE, View.HIDDEN}
    assert "feedback" not in cfg.data.files
    repos = {j.hf_repo for j in cfg.judges}
    assert {
        "Dream-org/Dream-v0-Instruct-7B",
        "Qwen/Qwen2.5-7B-Instruct",
        "GSAI-ML/LLaDA-8B-Instruct",
        "meta-llama/Meta-Llama-3-8B-Instruct",
    } <= repos
    pairs = {j.pair for j in cfg.judges}
    assert pairs == {"A", "B"}
    assert any(j.readout is ReadoutMode.DENOISE for j in cfg.judges)
    assert len({j.id for j in cfg.judges}) == len(cfg.judges)


def test_smoke_config_loads():
    cfg = load_config(SMOKE)
    assert not cfg.wandb.enabled
    assert cfg.data.sample_size is not None and cfg.data.sample_size <= 20
    assert [j.backend for j in cfg.judges] == ["hf_causal"]


def test_denoise_requires_diffusion_backend_and_steps():
    raw = yaml.safe_load(FULL.read_text())
    bad = dict(raw["judges"][0], id="x", backend="vllm", readout="denoise")
    raw["judges"] = [bad]
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw)


def test_unknown_key_rejected():
    raw = yaml.safe_load(SMOKE.read_text())
    raw["typo_field"] = 1
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw)


def test_create_run_dir_writes_manifest(tmp_path):
    cfg = load_config(SMOKE)
    cfg = cfg.model_copy(update={"output_dir": tmp_path})
    run_dir = create_run_dir(cfg, run_id="test-run")
    assert run_dir == tmp_path / "test-run"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    for key in ("run_id", "created_at", "git_commit", "git_dirty", "packages", "platform", "gpu", "data_sha256"):
        assert key in manifest
    for name, path in cfg.data.files.items():
        assert manifest["data_sha256"][name] == file_sha256(path)
    assert manifest["packages"]["pydantic"]
    assert load_config(run_dir / "config.yaml") == cfg
    with pytest.raises(FileExistsError):
        create_run_dir(cfg, run_id="test-run")


def test_checksum_mismatch_raises(tmp_path):
    cfg = load_config(SMOKE)
    data = cfg.data.model_copy(update={"sha256": {"answer": "0" * 64}})
    cfg = cfg.model_copy(update={"output_dir": tmp_path, "data": data})
    with pytest.raises(ValueError, match="sha256"):
        create_run_dir(cfg, run_id="bad")
