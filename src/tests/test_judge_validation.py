"""Judge validation set: building planted rows and scoring judges."""

import json

import pytest

from scripts.build_judge_validation import build
from scripts.score_judge import score
from src.evaluation.judge import answer_id, extract_claims

CTX = [{"n": 1, "text": "Store credit never expires."}]


def answers():
    return [{"question": "Does store credit expire after a year?", "outcome": "answered",
             "answer": "Store credit never expires [Source 1].", "contexts": CTX},
            {"question": "What is the offline storage limit per device?", "outcome": "answered",
             "answer": "The offline storage limit per device is 5 GB. [Source 1]", "contexts": CTX}]


def test_build_replaces_or_appends_one_claim(monkeypatch):
    import scripts.build_judge_validation as b
    monkeypatch.setattr(b, "PLANTED", [
        ("flip", "Does store credit", "never expires", "expires yearly", "expires yearly"),
        ("added", "What is the offline", None, "It syncs hourly [Source 1].", "syncs hourly")])
    monkeypatch.setattr(b, "CLEAN", ["Does store credit"])
    rows = build(answers())
    assert [r["type"] for r in rows] == ["flip", "added", "clean"]
    assert rows[0]["answer"] == "Store credit expires yearly [Source 1]."
    assert [c["text"] for c in extract_claims(rows[1]["answer"])[0]] == [
        "The offline storage limit per device is 5 GB.", "It syncs hourly."]
    assert rows[2]["answer"] == answers()[0]["answer"] and rows[2]["key"] is None


def test_build_rejects_a_key_that_is_not_in_exactly_one_claim(monkeypatch):
    import scripts.build_judge_validation as b
    monkeypatch.setattr(b, "PLANTED", [("flip", "Does store credit", "never", "always", "absent")])
    monkeypatch.setattr(b, "CLEAN", [])
    with pytest.raises(ValueError):
        build(answers())


def judged(item, flags):
    claims, _ = extract_claims(item["answer"])
    for claim, flag in zip(claims, flags):
        claim["supported"] = not flag
    return {"id": answer_id(item["question"], item["answer"]), "claims": claims, "error": None}


def test_score_counts_catches_and_false_alarms():
    planted = {"question": "q1", "answer": "A is 5 [Source 1]. B is 10 GB [Source 1].",
               "type": "number", "split": "dev", "key": "10 GB"}
    clean = {"question": "q2", "answer": "C is true [Source 1].", "type": "clean",
             "split": "test", "key": None}
    s = score([planted, clean], [judged(planted, [True, False]), judged(clean, [True])])
    assert s["by_type"] == {"number": [0, 1]}
    assert s["false_alarms"] == [2, 2]
    assert s["misses"] == [("number", "B is 10 GB.")]
    assert score([planted, clean], [judged(planted, [False, True])], split="dev")["caught"] == [1, 1]
    assert score([planted, clean], [], split=None)["missing"] == 2
