"""Faithfulness judge: claim extraction, parsing, rate limits, resume and summary."""

import json
from types import SimpleNamespace

import pytest

from scripts.judge_answers import latest_rows, load_jsonl, run
from src.evaluation.judge import (JudgeError, QuotaExhausted, build_prompt, call_judge,
                                  extract_claims, judge_row, parse_verdicts, summarise, wilson)

CONTEXTS = [{"n": 1, "text": "Store credit never expires."},
            {"n": 2, "text": "Customs fees are the responsibility of the buyer."}]


def row(answer, question="Q?", outcome="answered"):
    return {"question": question, "answer": answer, "outcome": outcome,
            "contexts": CONTEXTS, "label": "now", "commit": "abc"}


def reply(*verdicts):
    return json.dumps({"verdicts": [{"claim": i, "supported": s, "sources": src}
                                    for i, s, src in verdicts]})


# -- claims --

def test_claims_drop_citation_marks_and_keep_cited_ids():
    claims, gaps = extract_claims("Store credit never expires [Source 1]. "
                                  "Customs fees are paid by the buyer [Source 1, 2].")
    assert [c["text"] for c in claims] == ["Store credit never expires.",
                                           "Customs fees are paid by the buyer."]
    assert [c["cited"] for c in claims] == [[1], [1, 2]] and gaps == []


def test_statements_about_the_documents_are_set_aside():
    claims, gaps = extract_claims(
        "The documents do not specify whether the period starts when the link is sent [Source 1].")
    assert claims == [] and len(gaps) == 1


def test_mixed_sentence_keeps_the_fact():
    claims, gaps = extract_claims("Sick leave does not accrue or carry over, and the documents "
                                  "do not specify any payout upon termination [Source 3].")
    assert [c["text"] for c in claims] == ["Sick leave does not accrue or carry over"]
    assert gaps == ["the documents do not specify any payout upon termination."]


def test_factual_negation_is_a_claim():
    claims, gaps = extract_claims("The shipping cost does not include customs fees [Source 2].")
    assert len(claims) == 1 and gaps == []


def test_short_fragments_are_skipped_and_line_references_normalised():
    claims, _ = extract_claims("No. Credit is forfeited on deletion[1\u2020L4-L5].")
    assert [c["text"] for c in claims] == ["Credit is forfeited on deletion."]
    assert claims[0]["cited"] == [1]


def test_citation_after_full_stop_does_not_merge_sentences():
    claims, _ = extract_claims("Retries happen 5 times. [Source 1] After that the hook is disabled.")
    assert [c["text"] for c in claims] == ["Retries happen 5 times.",
                                           "After that the hook is disabled."]
    assert [c["cited"] for c in claims] == [[1], []]


def test_prompt_numbers_claims_and_sources():
    claims, _ = extract_claims("Store credit never expires [Source 1].")
    prompt = build_prompt("Does credit expire?", CONTEXTS, claims)
    assert "1. Store credit never expires." in prompt
    assert "[Source 2]\nCustoms fees" in prompt and "Does credit expire?" in prompt


# -- parsing --

def test_parse_accepts_fences_and_string_booleans():
    raw = '```json\n{"verdicts": [{"claim": 1, "supported": "true", "sources": [1]}]}\n```'
    assert parse_verdicts(raw, 1) == {1: {"supported": True, "sources": [1]}}


@pytest.mark.parametrize("raw", [
    "not json",
    '{"verdicts": [{"claim": 1, "supported": true}]}',                  # claim 2 missing
    '{"verdicts": [{"claim": 1, "supported": "partly"}, {"claim": 2, "supported": true}]}',
])
def test_parse_rejects_incomplete_or_unclear_replies(raw):
    with pytest.raises(JudgeError):
        parse_verdicts(raw, 2)


# -- judging one answer --

def test_judge_row_retries_once_then_records_verdicts():
    replies = iter(["oops", reply((1, True, [1]), (2, False, []))])
    result = judge_row(row("Store credit never expires [Source 1]. "
                           "Customs fees are refunded on returns [Source 2]."),
                       lambda p: next(replies), "m", "low")
    assert result["error"] is None
    assert [c["supported"] for c in result["claims"]] == [True, False]
    assert result["claims"][0]["cited_supports"] is True


def test_judge_row_keeps_error_after_two_bad_replies():
    result = judge_row(row("Store credit never expires [Source 1]."), lambda p: "oops", "m", "low")
    assert result["error"].startswith("JudgeError")


def test_answer_without_claims_needs_no_call():
    def fail(prompt):
        raise AssertionError("called")
    result = judge_row(row("The documents do not mention a form [Source 1]."), fail, "m", "low")
    assert result["claims"] == [] and result["error"] is None


# -- rate limits --

def fake_completion(errors):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs["api_key"])
        if errors:
            raise RuntimeError(errors.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
    return completion, calls


def test_per_minute_limits_rotate_keys_then_wait():
    completion, calls = fake_completion(["429 rate limit tokens per minute"] * 2)
    waits = []
    assert call_judge("p", "m", "low", ["k1", "k2"], completion, waits.append) == "ok"
    assert calls == ["k1", "k2", "k1"] and len(waits) == 1


def test_daily_limit_on_every_key_stops_without_waiting():
    completion, _ = fake_completion(["429 Rate limit reached on tokens per day (TPD)"] * 2)
    waits = []
    with pytest.raises(QuotaExhausted):
        call_judge("p", "m", "low", ["k1", "k2"], completion, waits.append)
    assert waits == []


def test_other_errors_are_raised():
    completion, _ = fake_completion(["400 bad request: model not found"])
    with pytest.raises(RuntimeError):
        call_judge("p", "m", "low", ["k1"], completion, lambda s: None)


# -- run, resume, summary --

def test_run_resumes_and_retries_errors(tmp_path):
    answers = [row("Store credit never expires [Source 1].", "q1"),
               row("Customs fees are paid by the buyer [Source 2].", "q2"),
               row("I don't have enough information.", "q3", outcome="refused")]
    out = tmp_path / "judged.jsonl"
    replies = iter([reply((1, True, [1])), "bad", "bad"])
    status = run(answers, out, lambda p: next(replies), "m", "low", delay=0)
    assert status["judged"] == 2
    rows = latest_rows(load_jsonl(out), "m", "low")
    assert sorted(r["error"] is None for r in rows) == [False, True]

    seen = []
    run(answers, out, lambda p: seen.append(p) or reply((1, True, [2])), "m", "low", delay=0)
    assert len(seen) == 1                                     # only the errored answer
    assert all(r["error"] is None for r in latest_rows(load_jsonl(out), "m", "low"))
    assert latest_rows(load_jsonl(out), "other-model", "low") == []


def test_quota_stops_run_cleanly(tmp_path):
    def quota(prompt):
        raise QuotaExhausted("daily")
    status = run([row("Store credit never expires [Source 1].")], tmp_path / "j.jsonl",
                 quota, "m", "low", delay=0)
    assert status == {"judged": 0, "stopped_early": True, "remaining": 1}


def test_summary_rates_and_wilson_interval():
    lo, hi = wilson(4, 135)
    assert round(lo, 3) == 0.012 and round(hi, 3) == 0.074
    rows = [{"error": None, "gaps": ["g"], "claims": [
                {"supported": True, "cited_supports": True},
                {"supported": False, "cited_supports": False}]},
            {"error": None, "gaps": [], "claims": [{"supported": True, "cited_supports": False}]},
            {"error": "JudgeError: x", "gaps": [], "claims": [{"text": "c"}]}]
    s = summarise(rows)
    assert s["errors"] == 1 and s["gap_statements"] == 1
    assert (s["unsupported_claims"]["k"], s["unsupported_claims"]["n"]) == (1, 3)
    assert (s["answers_with_unsupported"]["k"], s["answers_with_unsupported"]["n"]) == (1, 2)
    assert (s["cited_source_supports"]["k"], s["cited_source_supports"]["n"]) == (1, 2)
