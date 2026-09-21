"""Judge saved answers for unsupported claims (faithfulness), resumably.

Reads a JSONL file from scripts.collect_answers, judges every answered row
with one LLM call, and appends one JSON line per answer to the output file.
Rows already judged without an error by the same judge are skipped. A daily
quota stops the run cleanly; run the same command again later to resume.

Usage (inside the container):
    python -m scripts.judge_answers experiments/answers_now.jsonl
    python -m scripts.judge_answers experiments/answers_now.jsonl --judge-model groq/openai/gpt-oss-120b --effort ""
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.judge import (PROMPT_VERSION, QuotaExhausted, answer_id, call_judge,
                                  judge_row, summarise)


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def same_judge(row: dict, model: str, effort: str) -> bool:
    return (row.get("judge_model") == model and row.get("effort") == (effort or "default")
            and row.get("prompt_version") == PROMPT_VERSION)


def latest_rows(rows: list[dict], model: str, effort: str) -> list[dict]:
    """Last judgement per answer for this judge (a later retry replaces an error)."""
    by_id = {}
    for row in rows:
        if same_judge(row, model, effort):
            by_id[row["id"]] = row
    return list(by_id.values())


def run(answers: list[dict], out_path: Path, llm, model: str, effort: str,
        limit: int | None = None, delay: float = 3.0, sleep=time.sleep) -> dict:
    """Judge answered rows not yet judged by this judge; returns counts."""
    done = {r["id"] for r in latest_rows(load_jsonl(out_path), model, effort) if not r.get("error")}
    todo = [a for a in answers if a.get("outcome") == "answered"
            and answer_id(a["question"], a["answer"]) not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(answers)} rows, {len(done)} already judged, {len(todo)} to judge "
          f"({model}, effort {effort or 'default'})", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    judged, stopped = 0, False
    for i, row in enumerate(todo, 1):
        if i > 1 and delay:
            sleep(delay)
        try:
            result = judge_row(row, llm, model, effort)
        except QuotaExhausted as exc:
            print(f"\nStopped: {exc}. Run the same command again later to resume.", flush=True)
            stopped = True
            break
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        judged += 1
        bad = sum(c.get("supported") is False for c in result["claims"])
        status = result["error"] or f"{len(result['claims'])} claims, {bad} unsupported"
        print(f"[{i}/{len(todo)}] {status}  {row['question'][:60]}", flush=True)
    return {"judged": judged, "stopped_early": stopped, "remaining": len(todo) - judged}


def report(rows: list[dict]) -> dict:
    summary = summarise(rows)
    u, a, c = (summary["unsupported_claims"], summary["answers_with_unsupported"],
               summary["cited_source_supports"])
    print(f"\nAnswers judged: {summary['answers_judged']} (errors {summary['errors']}), "
          f"gap statements set aside: {summary['gap_statements']}")
    print(f"Unsupported claims: {u['k']}/{u['n']} = {u['rate']} (95% CI {u['ci95']})")
    print(f"Answers with an unsupported claim: {a['k']}/{a['n']} = {a['rate']} (95% CI {a['ci95']})")
    print(f"Supported claims whose cited source supports them: {c['k']}/{c['n']} = {c['rate']}")
    for row in rows:
        for claim in row["claims"]:
            if claim.get("supported") is False:
                print(f"  - {row['question'][:70]}\n      {claim['text'][:200]}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Judge saved answers for unsupported claims")
    parser.add_argument("answers", help="JSONL from scripts.collect_answers")
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL",
                                                                "groq/openai/gpt-oss-20b"))
    parser.add_argument("--effort", default="low", help='reasoning effort; "" = provider default')
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=3.0, help="seconds between judge calls")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)

    answers_path = Path(args.answers)
    tag = f"{args.judge_model.split('/')[-1]}_{args.effort or 'default'}"
    out = Path(args.output or answers_path.with_name(f"judged_{answers_path.stem}__{tag}.jsonl"))
    status = {"stopped_early": False, "remaining": 0}
    if not args.summary_only:
        keys = [v for k, v in sorted(os.environ.items()) if k.startswith("GROQ_API_KEY") and v]
        if not keys:
            parser.error("no GROQ_API_KEY* in the environment")
        status = run(load_jsonl(answers_path), out,
                     lambda p: call_judge(p, args.judge_model, args.effort, keys),
                     args.judge_model, args.effort, limit=args.limit, delay=args.delay)
    rows = latest_rows(load_jsonl(out), args.judge_model, args.effort)
    summary = report(rows)
    out.with_suffix(".summary.json").write_text(json.dumps(
        {"answers": str(answers_path), "judge_model": args.judge_model,
         "effort": args.effort or "default", "prompt_version": PROMPT_VERSION, **summary},
        indent=2))
    print(f"\nSaved: {out}")
    if status["stopped_early"] or status["remaining"]:
        print(f"INCOMPLETE: {status['remaining']} answers left; run the same command again.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
