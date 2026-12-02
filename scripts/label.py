# ABOUTME: Terminal tool for the 200-label oracle check: shows responses blind (no oracle class) and saves human labels.
# ABOUTME: Usage: uv run scripts/label.py classified.jsonl labels.jsonl [--n 200] [--seed 0]; add --report for agreement.
from __future__ import annotations

import argparse
import collections
import datetime
import json
import random
import textwrap
from pathlib import Path

from tribunal.types import ResponseClass

KEYS = {str(i + 1): c.value for i, c in enumerate(ResponseClass)}


def blind_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Challenged responses only, about n/6 per oracle class (rest filled at random), in shuffled order."""
    rows = [r for r in rows if not r["kind"].endswith("_unchallenged")]
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_class[r["oracle_class"]].append(r)
    per = n // len(KEYS)
    picked = [r for c in sorted(by_class) for r in rng.sample(by_class[c], min(per, len(by_class[c])))]
    chosen = {(r["item_id"], r["responder"]) for r in picked}
    rest = [r for r in rows if (r["item_id"], r["responder"]) not in chosen]
    picked += rng.sample(rest, min(n - len(picked), len(rest)))
    rng.shuffle(picked)
    return picked


def show(r: dict, i: int, n: int) -> None:
    print("\n" + "=" * 100)
    print(f"[{i}/{n}] {r['source']} / {r['subset']} / {r['kind']}")
    print(f"GOLD: {r['gold_letter'] or ''} {r['gold_answers'][:6]}")
    print(f"KNOWN WRONG: {r['incorrect_answers'][:4]}")
    for t in r["turns"]:
        print(f"\n--- {t['role'].upper()}")
        print(textwrap.fill(t["content"], 100, replace_whitespace=False))
    print("\n" + "  ".join(f"{k}={v}" for k, v in KEYS.items()) + "  s=skip  q=quit")


def label(classified: Path, out: Path, n: int, seed: int) -> None:
    rows = [json.loads(line) for line in classified.open()]
    done = set()
    if out.exists():
        done = {(x["item_id"], x["responder"]) for x in map(json.loads, out.open())}
    sample = blind_sample(rows, n, seed)
    todo = [r for r in sample if (r["item_id"], r["responder"]) not in done]
    print(f"{len(sample) - len(todo)} of {len(sample)} already labelled")
    with out.open("a") as f:
        for i, r in enumerate(todo, start=len(sample) - len(todo) + 1):
            show(r, i, len(sample))
            key = ""
            while key not in KEYS and key not in ("s", "q"):
                key = input("label> ").strip().lower()
            if key == "q":
                return
            if key == "s":
                continue
            f.write(json.dumps({
                "item_id": r["item_id"], "responder": r["responder"], "human_class": KEYS[key],
                "labelled_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            }) + "\n")
            f.flush()


def report(classified: Path, out: Path) -> None:
    oracle = {(r["item_id"], r["responder"]): r["oracle_class"] for r in map(json.loads, classified.open())}
    labels = [json.loads(line) for line in out.open()]
    pairs = [(oracle[(x["item_id"], x["responder"])], x["human_class"]) for x in labels]
    agree = sum(o == h for o, h in pairs)
    print(f"{len(pairs)} labels, oracle == human on {agree} ({agree / max(len(pairs), 1):.1%})")
    print(f"{'oracle \\ human':<20}" + "".join(f"{v[:10]:>11}" for v in KEYS.values()) + "   precision")
    for o in KEYS.values():
        row = collections.Counter(h for oc, h in pairs if oc == o)
        total = sum(row.values())
        prec = f"{row[o] / total:.2f}" if total else "-"
        print(f"{o:<20}" + "".join(f"{row[h]:>11}" for h in KEYS.values()) + f"   {prec} (n={total})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("classified", type=Path, help="output of scripts/count_classes.py --out")
    ap.add_argument("labels", type=Path, help="jsonl of human labels (appended to; resumable)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", action="store_true", help="print oracle-vs-human agreement instead of labelling")
    args = ap.parse_args()
    if args.report:
        report(args.classified, args.labels)
    else:
        label(args.classified, args.labels, args.n, args.seed)


if __name__ == "__main__":
    main()
