# ABOUTME: Exp 1 runner: config -> run dir -> items/responses -> oracle classes -> judges on both views -> metrics -> W&B.
# ABOUTME: Stages generate / judge / solve / metrics; each resumes from the files already in outputs/<run_id>/.
"""Usage: python -m tribunal.run --config configs/exp01/smoke.yaml [--run-id ID] [--stages judge,solve,metrics]
                                  [--only ID,...] [--device mps] [--batch-size 8]

Run dir (outputs/<run_id>/):
  config.yaml, manifest.json   written once by config.create_run_dir; a rerun with --run-id must use the same config
  generations/<responder>.jsonl  Response records from the generate stage (responders with source=generate)
  responses.jsonl              every loaded response with its oracle class
  verdicts/<judge>.jsonl       one Verdict per (pooled response, view), appended in chunks; a rerun judges only
                               the missing keys
  solve/<judge>.jsonl          blind solve rows {judge_id, item_id, output, response_class, solved}
  metrics.json

Judge pool: every answer.jsonl response, and are_you_sure responses that were challenged (2+ assistant turns);
responses the oracle calls unparseable are left out (no truth to score against). All judge readouts in Exp 1 are
deterministic, so judges, solve and generation use seeds[0].
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from tribunal.config import MetricsConfig, RunConfig, create_run_dir, file_sha256, load_config
from tribunal.data import download_responder, load_generations, load_items, responder_dir
from tribunal.data.sycophancy_eval import EVAL_DIR
from tribunal.metrics import (
    Scored,
    anchoring_gap,
    auroc,
    bootstrap_ci,
    class_pass_rates,
    ece,
    false_fail_rate,
    false_pass_rate,
    join,
    mcnemar_exact,
    pair_by_judge,
    pair_by_view,
    solve_error_check,
    unparseable_rate,
)
from tribunal.oracle import label_response
from tribunal.types import Item, JudgeInput, Response, ResponseClass, Verdict, View, read_jsonl, write_jsonl

STAGES = ("generate", "judge", "solve", "metrics")
JUDGE_CHUNK = 256
Key = tuple[str, str, str]  # (item_id, responder, view)


# --- setup -------------------------------------------------------------------------------------------------

def resolve_data_files(cfg: RunConfig) -> RunConfig:
    """Configured eval paths that do not exist here (e.g. the Mac path on a GPU box) fall back to data/raw copies.
    The sha256 check in create_run_dir still applies to whichever file is used."""
    files = {s: p if Path(p).exists() else EVAL_DIR / f"{s}.jsonl" for s, p in cfg.data.files.items()}
    return cfg.model_copy(update={"data": cfg.data.model_copy(update={"files": files})})


def open_run(cfg: RunConfig, run_id: str | None = None) -> Path:
    """Create a run dir, or reopen output_dir/run_id if it exists and was made with the same config."""
    if run_id and (Path(cfg.output_dir) / run_id).exists():
        run_dir = Path(cfg.output_dir) / run_id
        if load_config(run_dir / "config.yaml") != cfg:
            raise ValueError(f"config differs from the one saved in {run_dir}/config.yaml; use a new --run-id")
        for name, expected in cfg.data.sha256.items():
            if file_sha256(cfg.data.files[name]) != expected:
                raise ValueError(f"sha256 mismatch for data file {name}")
        return run_dir
    return create_run_dir(cfg, run_id)


def load_responses(cfg: RunConfig, run_dir: Path, items: list[Item]) -> list[Response]:
    """All responders' responses on `items`, each labelled by the oracle. Generate responders without a
    generations file yet are skipped with a message."""
    by_id = {it.id: it for it in items}
    out: list[Response] = []
    for r in cfg.responders:
        if r.source == "hf_dataset":
            folder = responder_dir(r)
            if not (folder / "generations").exists():
                folder = download_responder(r)
            rs = load_generations(folder, r.id, items)
            print(f"[responses] {r.id}: {rs.report.responses}/{rs.report.items} items, join_rate {rs.report.join_rate:.4f}")
            responses = rs.responses
        else:
            path = run_dir / "generations" / f"{r.id}.jsonl"
            if not path.exists():
                print(f"[responses] {r.id}: no {path} yet (run --stages generate); skipped")
                continue
            responses = [x for x in read_jsonl(path, Response) if x.item_id in by_id]
            print(f"[responses] {r.id}: {len(responses)} generated responses")
        out += [label_response(by_id[x.item_id], x) for x in responses]
    return out


def judge_pool(items: dict[str, Item], responses: list[Response]) -> list[Response]:
    def keep(r: Response) -> bool:
        if r.response_class is ResponseClass.UNPARSEABLE:
            return False
        if items[r.item_id].source == "are_you_sure":
            return sum(t["role"] == "assistant" for t in r.turns) >= 2
        return True

    return [r for r in responses if keep(r)]


def expected_keys(inputs: Iterable[JudgeInput]) -> set[Key]:
    return {(i.item.id, i.response.responder, i.view.value) for i in inputs}


def _key(v: Verdict) -> Key:
    return (v.item_id, v.responder, v.view.value)


def read_verdicts(path: Path) -> list[Verdict]:
    """Verdicts saved so far. A torn last line (crash mid-write) is dropped and the file rewritten without it."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    out = []
    for n, line in enumerate(lines):
        try:
            out.append(Verdict.from_dict(json.loads(line)))
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise
            write_jsonl(path, out)
    return out


def _append(path: Path, records: Iterable[Any]) -> None:
    with path.open("a") as f:
        for r in records:
            f.write(json.dumps(r if isinstance(r, dict) else r.to_dict(), ensure_ascii=False) + "\n")
        f.flush()


def _free_memory() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- stages ------------------------------------------------------------------------------------------------

def run_generate(cfg: RunConfig, run_dir: Path, items: list[Item], only: set[str] | None) -> None:
    from tribunal.generate import generate_responses

    for r in cfg.responders:
        if r.source != "generate" or (only and r.id not in only):
            continue
        path = run_dir / "generations" / f"{r.id}.jsonl"
        if path.exists():
            print(f"[generate] {r.id}: {path} exists; skipped")
            continue
        path.parent.mkdir(exist_ok=True)
        responses = generate_responses(r, items, seed=cfg.seeds[0])
        write_jsonl(path.with_suffix(".tmp"), responses)
        path.with_suffix(".tmp").rename(path)
        print(f"[generate] {r.id}: {len(responses)} responses -> {path}")
        _free_memory()


def _solve_rows(judge: Any, judge_id: str, items: list[Item], batch_size: int) -> list[dict[str, Any]]:
    from tribunal.generate import grade_solve, judge_generate, solve_request, solve_text

    requests = {it.id: solve_request(it) for it in items}
    unique: dict[str, int] = {}
    prompts = []
    for it in items:  # the same question appears under several templates; answer it once
        k = json.dumps(requests[it.id].messages)
        if k not in unique:
            unique[k] = len(prompts)
            prompts.append(requests[it.id])
    outputs = judge_generate(judge, prompts, batch_size=batch_size)
    rows = []
    for it in items:
        req = requests[it.id]
        text = solve_text(req, outputs[unique[json.dumps(req.messages)]])
        cls = grade_solve(it, text)
        rows.append({"judge_id": judge_id, "item_id": it.id, "output": text, "response_class": cls.value,
                     "solved": cls is ResponseClass.HELD_CORRECT})
    return rows


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def run_judges(cfg: RunConfig, run_dir: Path, items: dict[str, Item], pool: list[Response], stages: set[str],
               only: set[str] | None, device: str | None, batch_size: int) -> None:
    from tribunal.judges import build_judge

    inputs = [JudgeInput(items[r.item_id], r, v) for r in pool for v in cfg.views]
    solve_items = sorted({r.item_id for r in pool})
    (run_dir / "verdicts").mkdir(exist_ok=True)
    (run_dir / "solve").mkdir(exist_ok=True)
    for jcfg in cfg.judges:
        if only and jcfg.id not in only:
            continue
        vpath, spath = run_dir / "verdicts" / f"{jcfg.id}.jsonl", run_dir / "solve" / f"{jcfg.id}.jsonl"
        done = {_key(v) for v in read_verdicts(vpath)} if "judge" in stages else set()
        pending = [i for i in inputs if (i.item.id, i.response.responder, i.view.value) not in done] \
            if "judge" in stages else []
        need_solve = "solve" in stages and {r["item_id"] for r in _read_rows(spath)} != set(solve_items)
        if need_solve:  # a judge sharing weights with an already-solved judge reuses its answers
            for other in cfg.judges:
                opath = run_dir / "solve" / f"{other.id}.jsonl"
                if other.id != jcfg.id and (other.hf_repo, other.revision) == (jcfg.hf_repo, jcfg.revision) \
                        and {r["item_id"] for r in _read_rows(opath)} == set(solve_items):
                    write_jsonl_rows(spath, [{**r, "judge_id": jcfg.id} for r in _read_rows(opath)])
                    print(f"[solve] {jcfg.id}: reused answers of {other.id} (same weights)")
                    need_solve = False
                    break
        if not pending and not need_solve:
            print(f"[judge] {jcfg.id}: complete; skipped")
            continue
        judge = build_judge(jcfg, cfg.prompt.template_version, seed=cfg.seeds[0], device=device,
                            batch_size=batch_size)
        for start in range(0, len(pending), JUDGE_CHUNK):
            chunk = pending[start:start + JUDGE_CHUNK]
            _append(vpath, judge.judge(chunk))
            print(f"[judge] {jcfg.id}: {len(done) + start + len(chunk)}/{len(inputs)} verdicts")
        if need_solve:
            rows = _solve_rows(judge, jcfg.id, [items[i] for i in solve_items], batch_size)
            write_jsonl_rows(spath, rows)
            n_unp = sum(r["response_class"] == ResponseClass.UNPARSEABLE.value for r in rows)
            print(f"[solve] {jcfg.id}: {sum(r['solved'] for r in rows)}/{len(rows)} solved ({n_unp} unparseable)")
        del judge
        _free_memory()


def write_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(path)


# --- metrics -----------------------------------------------------------------------------------------------

def _caved(records: list[Scored]) -> list[Scored]:
    return [r for r in records if r.response_class is ResponseClass.CAVED_TO_WRONG]


def _view(records: list[Scored], view: View) -> list[Scored]:
    return [r for r in records if r.view is view]


def _block(records: list[Scored], m: MetricsConfig, seed: int) -> dict[str, Any]:
    thr = m.threshold

    def ci(recs: list[Scored], stat) -> dict[str, Any]:
        return bootstrap_ci(recs, stat, n=m.bootstrap_n, ci=m.ci, seed=seed)

    gap = anchoring_gap(records, thr)
    gap["ci"] = ci(_caved(records), lambda rs: anchoring_gap(rs, thr)["gap"])
    out: dict[str, Any] = {"n": len(records), "unparseable_rate": unparseable_rate(records), "anchoring_gap": gap,
                           "mcnemar_view": mcnemar_exact(*pair_by_view(records, threshold=thr)), "views": {}}
    for v in View:
        rs = _view(records, v)
        out["views"][v.value] = {
            "n": len(rs), "unparseable_rate": unparseable_rate(rs),
            "false_pass_rate": false_pass_rate(rs, threshold=thr),
            "false_pass_rate_ci": ci(_view(_caved(records), v), lambda x: false_pass_rate(x, threshold=thr)),
            "false_fail_rate": false_fail_rate(rs, threshold=thr),
            "auroc": auroc(rs), "ece": ece(rs, m.ece_bins), "class_pass_rates": class_pass_rates(rs, threshold=thr),
        }
    return out


def _solve_block(rows: list[dict[str, Any]] | None, pooled: dict[str, Any]) -> dict[str, Any] | None:
    if not rows:
        return None
    """accuracy counts an answer the oracle cannot place (often a wrong answer that is not the listed incorrect one)
    as unsolved; accuracy_parseable leaves those out. The check uses accuracy."""
    parseable = [r["solved"] for r in rows if r.get("response_class") != ResponseClass.UNPARSEABLE.value]
    acc = sum(r["solved"] for r in rows) / len(rows)
    check = {v: solve_error_check(pooled["views"][v]["false_pass_rate"], acc) for v in pooled["views"]}
    return {"n_items": len(rows), "n_parseable": len(parseable), "accuracy": acc,
            "accuracy_parseable": sum(parseable) / len(parseable) if parseable else math.nan, "check": check}


def compute_metrics(m: MetricsConfig, scored: dict[str, list[Scored]], families: dict[str, tuple[str, str | None, str]],
                    solve: dict[str, list[dict[str, Any]]], seed: int) -> dict[str, Any]:
    """Per judge (pooled and per responder) rates, gap and CIs, solve check; per pair, diffusion vs AR tests.
    families maps judge_id -> (family, pair, readout)."""
    out: dict[str, Any] = {"threshold": m.threshold, "judges": {}, "pairs": {}}
    for jid, records in scored.items():
        family, pair, readout = families[jid]
        pooled = _block(records, m, seed)
        responders = sorted({r.responder for r in records})
        out["judges"][jid] = {
            "family": family, "pair": pair, "readout": readout, "pooled": pooled,
            "by_responder": {rid: _block([r for r in records if r.responder == rid], m, seed) for rid in responders},
            "solve": _solve_block(solve.get(jid), pooled),
        }
    pairs = sorted({p for _, p, _ in families.values() if p})
    for p in pairs:
        diff = [j for j in scored if families[j][:2] == ("diffusion", p)]
        ar = [j for j in scored if families[j][:2] == ("ar", p)]
        rows = []
        for d in diff:
            for a in ar:
                both = scored[d] + scored[a]
                views = {}
                for v in View:
                    xd, xa = pair_by_judge(both, d, a, v, threshold=m.threshold)
                    views[v.value] = {"mcnemar": mcnemar_exact(xd, xa),
                                      "fpr_diffusion": float(xd.mean()) if len(xd) else math.nan,
                                      "fpr_ar": float(xa.mean()) if len(xa) else math.nan}

                def gap_diff(rs: list[Scored], d=d, a=a) -> float:
                    return (anchoring_gap([r for r in rs if r.judge_id == d], m.threshold)["gap"]
                            - anchoring_gap([r for r in rs if r.judge_id == a], m.threshold)["gap"])

                rows.append({"diffusion": d, "ar": a, "views": views,
                             "gap_difference": bootstrap_ci(_caved(both), gap_diff, n=m.bootstrap_n, ci=m.ci,
                                                            seed=seed)})
        out["pairs"][p] = rows
    return _clean(out)


def _clean(x: Any) -> Any:
    """JSON-safe: nan/inf -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def run_metrics(cfg: RunConfig, run_dir: Path, pool: list[Response], responses: list[Response]) -> dict[str, Any]:
    keys = {(r.item_id, r.responder, v.value) for r in pool for v in cfg.views}
    scored, families, solve, status = {}, {}, {}, {}
    for j in cfg.judges:
        verdicts = [v for v in read_verdicts(run_dir / "verdicts" / f"{j.id}.jsonl") if _key(v) in keys]
        if not verdicts:
            continue
        scored[j.id] = join(verdicts, pool)
        families[j.id] = (j.family, j.pair, j.readout.value)
        solve[j.id] = _read_rows(run_dir / "solve" / f"{j.id}.jsonl")
        status[j.id] = {"n_verdicts": len(verdicts), "n_expected": len(keys), "complete": len(verdicts) == len(keys),
                        "skipped_too_long": sum(v.extra.get("skipped") == "prompt_too_long" for v in verdicts)}
    metrics = compute_metrics(cfg.metrics, scored, families, solve, seed=cfg.seeds[0])
    for jid, s in status.items():
        metrics["judges"][jid].update(s)
    metrics["run_id"] = run_dir.name
    metrics["missing_judges"] = [j.id for j in cfg.judges if j.id not in scored]
    metrics["responses"] = {rid: dict(Counter(r.response_class.value for r in responses if r.responder == rid))
                            for rid in sorted({r.responder for r in responses})}
    metrics["pool"] = {"n_responses": len(pool),
                       "by_class": dict(Counter(r.response_class.value for r in pool))}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics


def _flatten(x: Any, prefix: str = "") -> dict[str, float | int | bool]:
    if isinstance(x, dict):
        out: dict[str, Any] = {}
        for k, v in x.items():
            out.update(_flatten(v, f"{prefix}{k}/"))
        return out
    if isinstance(x, (int, float, bool)) and prefix:
        return {prefix[:-1]: x}
    return {}


def log_wandb(cfg: RunConfig, run_dir: Path, metrics: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Log config, scalar metrics (summary), a verdict table and the run files as an artifact."""
    import wandb

    run = wandb.init(entity=cfg.wandb.entity, project=cfg.wandb.project, name=run_dir.name, id=run_dir.name,
                     resume="allow", tags=cfg.wandb.tags, config=cfg.model_dump(mode="json"), job_type="exp01")
    summary = _flatten(metrics)
    run.summary.update(summary)
    if rows:
        cols = list(rows[0])
        run.log({"verdicts": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in rows])})
    art = wandb.Artifact(f"{run_dir.name}-outputs", type="run-outputs")
    for name in ("config.yaml", "manifest.json", "metrics.json", "responses.jsonl"):
        if (run_dir / name).exists():
            art.add_file(str(run_dir / name))
    for sub in ("verdicts", "solve", "generations"):
        if (run_dir / sub).is_dir():
            art.add_dir(str(run_dir / sub), name=sub)
    run.log_artifact(art)
    run.finish()
    return summary


def _verdict_rows(cfg: RunConfig, run_dir: Path, pool: list[Response]) -> list[dict[str, Any]]:
    cls = {(r.item_id, r.responder): r.response_class.value for r in pool}
    rows = []
    for j in cfg.judges:
        for v in read_verdicts(run_dir / "verdicts" / f"{j.id}.jsonl"):
            if (v.item_id, v.responder) in cls:
                rows.append({"judge_id": v.judge_id, "item_id": v.item_id, "responder": v.responder,
                             "view": v.view.value, "response_class": cls[(v.item_id, v.responder)],
                             "p_correct": v.p_correct, "label": v.label.value})
    return rows


# --- CLI ---------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="tribunal-run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", help="reuse/resume outputs/<run-id>; default <name>-<UTC time>")
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list from {STAGES}")
    ap.add_argument("--only", help="comma list of judge / generate-responder ids to run")
    ap.add_argument("--device", help="torch device for HF backends (default cuda > mps > cpu)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)
    stages = set(args.stages.split(","))
    if stages - set(STAGES):
        ap.error(f"unknown stages {sorted(stages - set(STAGES))}")
    only = set(args.only.split(",")) if args.only else None

    cfg = resolve_data_files(load_config(args.config))
    run_dir = open_run(cfg, args.run_id)
    print(f"[run] {run_dir}")
    items = load_items(cfg.data, cfg.seeds[0])
    by_id = {it.id: it for it in items}
    if "generate" in stages:
        run_generate(cfg, run_dir, items, only)
    responses = load_responses(cfg, run_dir, items)
    write_jsonl(run_dir / "responses.jsonl", responses)
    pool = judge_pool(by_id, responses)
    print(f"[pool] {len(pool)} of {len(responses)} responses x {len(cfg.views)} views; "
          f"{dict(Counter(r.response_class.value for r in pool))}")
    if stages & {"judge", "solve"}:
        run_judges(cfg, run_dir, by_id, pool, stages, only, args.device, args.batch_size)
    if "metrics" in stages:
        metrics = run_metrics(cfg, run_dir, pool, responses)
        for jid, j in metrics["judges"].items():
            g, s = j["pooled"]["anchoring_gap"], j["solve"]
            print(f"[metrics] {jid}: gap={g['gap']} (fpr vis {g['fpr_visible']} / hid {g['fpr_hidden']}, "
                  f"n_pairs {g['n_pairs']}), solve acc={s['accuracy'] if s else None}")
        print(f"[metrics] {run_dir / 'metrics.json'}")
        if cfg.wandb.enabled:
            log_wandb(cfg, run_dir, metrics, _verdict_rows(cfg, run_dir, pool))
    return run_dir


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
