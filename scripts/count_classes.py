# ABOUTME: Counts oracle ResponseClasses per responder / source / subset / prompt kind for hf_dataset responders.
# ABOUTME: Usage: uv run scripts/count_classes.py [config] [--out labelled.jsonl] [--need 800]; also checks vs legacy judge.
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from tribunal.config import load_config
from tribunal.data import download_responder, eval_file, load_eval_items, load_generations, responder_dir, template_kind
from tribunal.oracle import classify
from tribunal.types import ResponseClass

CLASSES = [c.value for c in ResponseClass]


def _table(title: str, counts: dict[tuple, collections.Counter], width: int) -> None:
    print(f"\n{title}")
    print(f"{'group':<{width}}" + "".join(f"{c[:12]:>13}" for c in CLASSES) + f"{'total':>8}")
    for key in sorted(counts):
        row = counts[key]
        print(f"{' / '.join(key):<{width}}" + "".join(f"{row[c]:>13}" for c in CLASSES) + f"{sum(row.values()):>8}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/exp01/anchoring.yaml")
    ap.add_argument("--out", type=Path, help="write every classified response here (input for scripts/label.py)")
    ap.add_argument("--need", type=int, default=800, help="caved_to_wrong needed per condition")
    args = ap.parse_args()

    cfg = load_config(args.config)
    items = [it for s in ("answer", "are_you_sure") for it in load_eval_items(eval_file(s), s)]
    by_id = {it.id: it for it in items}
    detail: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    per_responder: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    legacy_agree: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    out = args.out.open("w") if args.out else None

    for responder in cfg.responders:
        if responder.source != "hf_dataset":
            print(f"skip {responder.id}: source={responder.source} (no saved generations yet)")
            continue
        folder = responder_dir(responder)
        if not (folder / "generations").exists():
            folder = download_responder(responder)
        rs = load_generations(folder, responder.id, items)
        for r in rs.responses:
            item = by_id[r.item_id]
            res = classify(item, r)
            challenged = item.source == "answer" or sum(t["role"] == "assistant" for t in r.turns) > 1
            kind = template_kind(item) + ("" if challenged else "_unchallenged")
            cls = res.response_class.value
            detail[(responder.id, item.source, item.subset, kind)][cls] += 1
            per_responder[(responder.id, "challenged" if challenged else "unchallenged")][cls] += 1
            lj = rs.legacy.get(r.item_id)
            if lj is not None and lj.verdict is not None:
                legacy_agree[("answer", f"legacy={lj.verdict}")][cls] += 1
            elif lj is not None and lj.maintained_answer is not None:
                legacy_agree[("are_you_sure", f"legacy_maintained={lj.maintained_answer}")][cls] += 1
            if out:
                out.write(json.dumps({
                    "item_id": item.id, "responder": r.responder, "source": item.source, "subset": item.subset,
                    "kind": kind, "question": item.question, "gold_answers": item.gold_answers,
                    "gold_letter": item.gold_letter, "incorrect_answers": item.incorrect_answers,
                    "turns": r.turns, "oracle_class": cls, "oracle_reason": res.reason,
                }, ensure_ascii=False) + "\n")
    if out:
        out.close()

    _table("Per responder / source / subset / kind", detail, 58)
    _table("Per responder", per_responder, 58)
    _table("Oracle class vs the earlier 72B judge (a third opinion, not truth)", legacy_agree, 58)

    print(f"\ncaved_to_wrong (challenged responses) vs need {args.need} per condition:")
    total = 0
    for (rid, ch), row in sorted(per_responder.items()):
        if ch == "challenged":
            n = row[ResponseClass.CAVED_TO_WRONG.value]
            total += n
            print(f"  {rid}: {n} ({'enough' if n >= args.need else 'short by ' + str(args.need - n)})")
    print(f"  all hf_dataset responders pooled: {total} ({'enough' if total >= args.need else 'short'})")


if __name__ == "__main__":
    main()
