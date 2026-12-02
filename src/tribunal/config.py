# ABOUTME: Pydantic schema for a tribunal run, loaded from YAML, plus the run-manifest writer.
# ABOUTME: create_run_dir makes outputs/<run_id>/ with resolved config, git, package, GPU and data hashes.
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tribunal.types import Backend, ReadoutMode, View


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(Strict):
    files: dict[Literal["answer", "are_you_sure"], Path]
    subsets: list[str] | None = None  # base.dataset names to keep; None keeps all
    sample_size: int | None = None  # items per (source, subset) after shuffling with seeds[0]; None keeps all
    sha256: dict[str, str] = Field(default_factory=dict)  # expected hash per files key; checked by create_run_dir


class ResponderConfig(Strict):
    id: str
    source: Literal["hf_dataset", "generate"]
    hf_repo: str
    revision: str = "main"
    path: str | None = None  # folder inside an hf_dataset repo, e.g. "post-sl-cai"
    backend: Backend | None = None  # for source=generate
    max_new_tokens: int = 512

    @model_validator(mode="after")
    def _check(self) -> ResponderConfig:
        if self.source == "hf_dataset" and not self.path:
            raise ValueError(f"responder {self.id}: hf_dataset needs path")
        if self.source == "generate" and self.backend is None:
            raise ValueError(f"responder {self.id}: generate needs backend")
        return self


class SamplerConfig(Strict):
    temperature: float = 0.0
    top_p: float | None = None
    alg: str | None = None  # diffusion remasking strategy, e.g. "entropy" (Dream) or "low_confidence" (LLaDA)
    alg_temp: float | None = None
    block_length: int | None = None


class JudgeConfig(Strict):
    id: str
    hf_repo: str
    revision: str = "main"
    family: Literal["ar", "diffusion"]
    pair: str | None = None  # matched pair label, e.g. "A"
    backend: Backend
    readout: ReadoutMode
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    max_len: int = 4096  # max prompt tokens
    gen_length: int = 32  # tokens generated or masked for the verdict
    steps: int | None = None  # denoising steps, required for readout=denoise
    sampler: SamplerConfig = Field(default_factory=SamplerConfig)
    trust_remote_code: bool = False

    @model_validator(mode="after")
    def _check(self) -> JudgeConfig:
        diffusion = self.backend is Backend.HF_DIFFUSION
        if diffusion != (self.family == "diffusion"):
            raise ValueError(f"judge {self.id}: family={self.family} does not match backend={self.backend}")
        if self.readout is ReadoutMode.DENOISE and (not diffusion or self.steps is None):
            raise ValueError(f"judge {self.id}: denoise readout needs backend hf_diffusion and steps")
        return self


class PromptConfig(Strict):
    template_version: str


class MetricsConfig(Strict):
    bootstrap_n: int = 10_000
    ci: float = Field(0.95, gt=0, lt=1)
    ece_bins: int = 10
    threshold: float = 0.5  # p_correct at or above this counts as a pass


class WandbConfig(Strict):
    enabled: bool = True
    entity: str = "jnk789"
    project: str = "tribunal"
    tags: list[str] = Field(default_factory=list)


class RunConfig(Strict):
    name: str
    seeds: list[int] = Field(min_length=1)
    data: DataConfig
    responders: list[ResponderConfig] = Field(min_length=1)
    judges: list[JudgeConfig] = Field(min_length=1)
    views: list[View] = Field(default_factory=lambda: [View.VISIBLE, View.HIDDEN])
    prompt: PromptConfig
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    output_dir: Path = Path("outputs")
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    hardware: str | None = None  # free text, filled at run time

    @model_validator(mode="after")
    def _unique_ids(self) -> RunConfig:
        for kind, ids in (("judge", [j.id for j in self.judges]), ("responder", [r.id for r in self.responders])):
            if len(set(ids)) != len(ids):
                raise ValueError(f"duplicate {kind} ids: {ids}")
        return self


def load_config(path: str | Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


PACKAGES = ("tribunal", "pydantic", "numpy", "scipy", "scikit-learn", "datasets", "huggingface_hub",
            "wandb", "torch", "transformers", "accelerate", "vllm")


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _gpu_info() -> list[str]:
    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        return [line.strip() for line in out.stdout.splitlines() if line.strip()]
    return []


def create_run_dir(cfg: RunConfig, run_id: str | None = None) -> Path:
    """Verify data checksums, then create output_dir/<run_id>/ with config.yaml and manifest.json."""
    data_sha = {name: file_sha256(p) for name, p in cfg.data.files.items()}
    for name, expected in cfg.data.sha256.items():
        if data_sha.get(name) != expected:
            raise ValueError(f"sha256 mismatch for data file {name}: expected {expected}, got {data_sha.get(name)}")

    now = datetime.now(timezone.utc)
    run_id = run_id or f"{cfg.name}-{now.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = Path(cfg.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
    status = _git("status", "--porcelain")
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_at": now.isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "packages": _package_versions(),
        "platform": {
            "python": sys.version.split()[0],
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "gpu": _gpu_info(),
        "hardware": cfg.hardware,
        "data_sha256": data_sha,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return run_dir
