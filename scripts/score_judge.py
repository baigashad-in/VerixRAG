"""Score a judge on the planted-error validation set.

For every planted row, the claim containing the row's key must be judged
unsupported (a catch). Every other claim, in planted and clean rows, is a
real claim the judges and a manual check found supported; flagging one is
counted as a false alarm.

Usage:
    python -m scripts.score_judge datasets/judge_validation.jsonl experiments/judged_val__gpt-oss-120b_default.jsonl [more judged files]
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.judge import answer_id, wilson

TYPES = ["number", "flip", "context", "added", "consequence"]


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def score(dataset: list[dict], judged: list[dict], split: str | None = None) -> dict:
    """Catches per error type and false alarms on the other claims."""
    by_id = {}
    for row in judged:                                   # last judgement per answer wins
        if not row.get("error"):
            by_id[row["id"]] = row
    caught, false_alarm, missing = defaultdict(lambda: [0, 0]), [0, 0], 0
    misses, alarms = [], []
    for item in dataset:
        if split and item["split"] != split:
            continue
        row = by_id.get(answer_id(item["question"], item["answer"]))
        if row is None:
            missing += 1
            continue
        for claim in row["claims"]:
            flagged = claim.get("supported") is False
            if item["key"] and item["key"] in claim["text"]:
                caught[item["type"]][0] += flagged
                caught[item["type"]][1] += 1
                if not flagged:
                    misses.append((item["type"], claim["text"]))
            else:
                false_alarm[0] += flagged
                false_alarm[1] += 1
                if flagged:
                    alarms.append((item["type"], claim["text"]))
    total = [sum(v[0] for v in caught.values()), sum(v[1] for v in caught.values())]
    return {"by_type": {t: caught[t] for t in TYPES if caught[t][1]}, "caught": total,
            "false_alarms": false_alarm, "missing": missing, "misses": misses, "alarms": alarms}


def fmt(k: int, n: int) -> str:
    if not n:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({k / n:.0%}, {lo:.0%}-{hi:.0%})"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score judges on the validation set")
    parser.add_argument("dataset")
    parser.add_argument("judged", nargs="+")
    parser.add_argument("--split", choices=["dev", "test"], default=None)
    args = parser.parse_args(argv)
    dataset = load(args.dataset)
    for path in args.judged:
        rows = load(path)
        name = (f"{rows[0]['judge_model']} ({rows[0]['effort']}, prompt {rows[0]['prompt_version']})"
                if rows else path)
        s = score(dataset, rows, args.split)
        print(f"\n== {name}{' - ' + args.split if args.split else ''}")
        for kind, (k, n) in s["by_type"].items():
            print(f"  caught {kind:12} {fmt(k, n)}")
        print(f"  caught, all types   {fmt(*s['caught'])}")
        print(f"  false alarms        {fmt(*s['false_alarms'])}  (other claims flagged)")
        if s["missing"]:
            print(f"  NOT JUDGED: {s['missing']} rows - run judge_answers on the dataset first")
        for kind, text in s["misses"]:
            print(f"    missed {kind}: {text[:150]}")
        for kind, text in s["alarms"]:
            print(f"    false alarm ({kind} row): {text[:150]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
