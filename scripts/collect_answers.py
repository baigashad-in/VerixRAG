"""Collect app answers with the full chunks the model saw, for offline judging.

Runs in-scope eval questions through the RAG pipeline (built exactly as the
API builds it) and appends one JSON line per question: answer, outcome,
cited source numbers and the full text of every chunk sent to the model.
Resumable: questions already saved without an error are skipped.

Usage (inside the container):
    python -m scripts.collect_answers --label now --commit <git sha> --limit 100 --seed 7
"""

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REFUSAL = re.compile(
    r"(don't|do not|don\u2019t) have enough information|could(n't|n\u2019t| not) find any relevant",
    re.I)
CITATION = re.compile(
    r"[\[\(\u3010]\s*(?:sources?\s*)?(\d+(?:\s*(?:,|;|&|and|-|\u2013|sources?)\s*\d+)*)"
    r"(?:\u2020[^\]\)\u3011]*)?\s*[\]\)\u3011]",
    re.I)
RATE_LIMIT = ("429", "rate", "quota", "limit")


def load_questions(path: str, limit: int | None, seed: int | None) -> list[dict]:
    """Unique in-scope eval items in file order, shuffled with seed, first limit."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["questions"] if isinstance(raw, dict) and "questions" in raw else raw
    picked, seen = [], set()
    for item in items:
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        category = item.get("category") or meta.get("category", "")
        if category == "out_of_scope" or item["question"] in seen:
            continue
        seen.add(item["question"])
        picked.append({"question": item["question"], "category": category,
                       "ground_truth": item.get("ground_truth_answer",
                                                item.get("expected_answer", ""))})
    if seed is not None:
        random.Random(seed).shuffle(picked)
    return picked[:limit] if limit else picked


def cited_ids(answer: str) -> list[int]:
    """Source numbers cited in the answer, ranges like 1-3 expanded."""
    ids: set[int] = set()
    for group in CITATION.findall(answer):
        for lo, hi, single in re.findall(r"(\d+)\s*[-\u2013]\s*(\d+)|(\d+)", group):
            if single:
                ids.add(int(single))
            elif int(hi) - int(lo) < 50:
                ids.update(range(int(lo), int(hi) + 1))
    return sorted(ids)


def contexts_from(result: dict) -> list[dict]:
    """Full text of the chunks the generator saw, numbered as in the prompt."""
    for key in ("chunks", "retrieval_results", "sources", "contexts"):
        value = result.get(key)
        if isinstance(value, list) and value:
            out = []
            for n, chunk in enumerate(value, 1):
                if isinstance(chunk, dict):
                    text, meta, chunk_id = chunk.get("content"), chunk.get("metadata") or {}, chunk.get("chunk_id")
                else:
                    text = getattr(chunk, "content", None)
                    meta = getattr(chunk, "metadata", None) or {}
                    chunk_id = getattr(chunk, "chunk_id", None)
                if text is None:
                    break
                out.append({"n": n, "chunk_id": chunk_id,
                            "source": meta.get("source") or meta.get("filename"),
                            "section": meta.get("section", ""), "text": text})
            if out:
                return out
    return []


def outcome_of(result: dict, answer: str, cited: list[int]) -> str:
    if result.get("abstained"):
        return "abstained"
    if not answer.strip():
        return "empty"
    if REFUSAL.search(answer) and not cited:
        return "refused"
    return "answered"


def done_questions(path: Path) -> set[str]:
    """Questions already saved without an error."""
    done = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("outcome") != "error":
                    done.add(row["question"])
    return done


def ask(pipeline, question: str, top_k: int, retries: int, wait_s: float, sleep) -> dict:
    """One pipeline call; waits and retries on rate limits, raises otherwise."""
    for attempt in range(retries + 1):
        try:
            return pipeline.answer(query=question, top_k=top_k,
                                   check_hallucination=False, return_chunks=True)
        except Exception as exc:
            if attempt == retries or not any(t in str(exc).lower() for t in RATE_LIMIT):
                raise
            print(f"    rate limited, waiting {wait_s:.0f}s", flush=True)
            sleep(wait_s)


def collect(pipeline, questions: list[dict], out_path: Path, label: str, commit: str,
            top_k: int = 8, delay: float = 2.0, max_errors: int = 3,
            retries: int = 2, wait_s: float = 30.0, sleep=time.sleep) -> dict:
    """Answer each question not yet saved and append one JSON line per question."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_questions(out_path)
    todo = [q for q in questions if q["question"] not in done]
    print(f"{len(questions)} questions, {len(done & {q['question'] for q in questions})} "
          f"already saved, {len(todo)} to ask (label {label}, commit {commit})", flush=True)
    counts, errors_in_row, stopped = Counter(), 0, False
    for i, item in enumerate(todo, 1):
        if i > 1 and delay:
            sleep(delay)
        t0 = time.perf_counter()
        try:
            result = ask(pipeline, item["question"], top_k, retries, wait_s, sleep)
            error = None
        except Exception as exc:
            result, error = {}, f"{type(exc).__name__}: {str(exc)[:300]}"
        answer = result.get("answer", "") or ""
        cited = cited_ids(answer)
        outcome = "error" if error else outcome_of(result, answer, cited)
        row = {**item, "label": label, "commit": commit,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "outcome": outcome, "answer": answer, "cited": cited,
               "contexts": contexts_from(result), "model": result.get("model"),
               "usage": result.get("usage"), "error": error,
               "ms": round((time.perf_counter() - t0) * 1000, 1)}
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        counts[outcome] += 1
        print(f"[{i}/{len(todo)}] {outcome:9} {len(row['contexts'])} chunks, "
              f"cites {cited}  {item['question'][:60]}", flush=True)
        errors_in_row = errors_in_row + 1 if error else 0
        if error:
            print(f"    {error[:200]}", flush=True)
        if max_errors and errors_in_row >= max_errors:
            stopped = True
            print(f"\nStopped after {errors_in_row} errors in a row; run again later to resume.",
                  flush=True)
            break
    return {"asked": sum(counts.values()), "outcomes": dict(counts), "stopped_early": stopped,
            "remaining": len(todo) - sum(counts.values()) + counts["error"]}


async def _run_with_app(fn):
    """Build the pipeline through the API's own startup, then run fn(pipeline)."""
    from src.api import main as app_main
    async with app_main.lifespan(app_main.app):
        pipeline = app_main.app_state["pipeline"]
        return fn(getattr(pipeline, "rag", pipeline))     # unwrap GuardedRAGPipeline


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Collect answers with full contexts")
    parser.add_argument("--label", required=True, help="version label, e.g. now or before-dec")
    parser.add_argument("--commit", default="unknown", help="git commit of the code being run")
    parser.add_argument("--dataset", default="experiments/eval_dataset.json")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between questions")
    parser.add_argument("--max-errors", type=int, default=3,
                        help="stop after this many errors in a row (0 = never)")
    parser.add_argument("--output", default=None,
                        help="JSONL file (default experiments/answers_<label>.jsonl)")
    args = parser.parse_args(argv)

    questions = load_questions(args.dataset, args.limit, args.seed)
    out = Path(args.output or f"experiments/answers_{args.label}.jsonl")
    summary = asyncio.run(_run_with_app(lambda p: collect(
        p, questions, out, args.label, args.commit, top_k=args.top_k,
        delay=args.delay, max_errors=args.max_errors)))
    print(f"\nOutcomes: {summary['outcomes']}  saved to {out}")
    if summary["stopped_early"] or summary["remaining"]:
        print(f"INCOMPLETE: {summary['remaining']} questions left; run the same command again.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
