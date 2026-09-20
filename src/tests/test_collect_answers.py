"""Answer collection for offline judging: selection, parsing, resume, rate limits."""

import json
from types import SimpleNamespace

from scripts.collect_answers import (cited_ids, collect, contexts_from, load_questions,
                                     outcome_of)


def chunk(text, n):
    return SimpleNamespace(content=text, chunk_id=100 + n,
                           metadata={"source": f"doc{n}.md", "section": f"S{n}"})


class FakePipeline:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def answer(self, query, top_k, check_hallucination, return_chunks):
        self.calls.append(query)
        item = self.answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def answered(text):
    return {"answer": text, "chunks": [chunk("Refunds take 30 days. " * 50, 1),
                                       chunk("Gift cards are final.", 2)],
            "model": "m"}


def write_dataset(tmp_path):
    items = [{"question": f"q{i}", "ground_truth_answer": f"gt{i}",
              "metadata": {"category": "easy"}} for i in range(6)]
    items.append({"question": "off", "metadata": {"category": "out_of_scope"}})
    items.append({"question": "q1", "metadata": {"category": "easy"}})          # duplicate
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(items))
    return str(path)


def test_questions_are_in_scope_unique_and_seeded(tmp_path):
    path = write_dataset(tmp_path)
    a = load_questions(path, limit=4, seed=7)
    assert [q["question"] for q in a] == [q["question"] for q in load_questions(path, 4, 7)]
    assert len(a) == 4 and all(q["question"] != "off" for q in a)
    assert len(load_questions(path, None, None)) == 6
    assert load_questions(path, None, None)[0] == {"question": "q0", "category": "easy",
                                                   "ground_truth": "gt0"}


def test_cited_ids_cover_common_formats():
    text = "A [Source 1]. B [Sources 2 and 4]. C (Source 3). D [1][5]. E [Source 6-8]."
    assert cited_ids(text) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert cited_ids("No citations here.") == []
    assert cited_ids("Old format [1\u2020L4-L5][4\u2020L1-L4].") == [1, 4]


def test_contexts_keep_full_text_and_numbering():
    ctx = contexts_from(answered("x [Source 1]."))
    assert [c["n"] for c in ctx] == [1, 2]
    assert len(ctx[0]["text"]) == len("Refunds take 30 days. " * 50)
    assert ctx[1] == {"n": 2, "chunk_id": 102, "source": "doc2.md", "section": "S2",
                      "text": "Gift cards are final."}
    assert contexts_from({"answer": "x"}) == []


def test_outcomes():
    assert outcome_of({"abstained": {"passed": False}}, "I don't have enough information", []) == "abstained"
    assert outcome_of({}, "I don't have enough information in the documents.", []) == "refused"
    assert outcome_of({}, "Refunds take 30 days [Source 1].", [1]) == "answered"
    assert outcome_of({}, "  ", []) == "empty"


def test_collect_writes_rows_and_resumes(tmp_path):
    questions = [{"question": f"q{i}", "category": "easy", "ground_truth": ""} for i in range(3)]
    out = tmp_path / "answers.jsonl"
    pipe = FakePipeline([answered("Refunds take 30 days [Source 1]."),
                         ValueError("boom"),
                         answered("Gift cards are final [Source 2].")])
    summary = collect(pipe, questions, out, "now", "abc123", delay=0, sleep=lambda s: None)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["outcome"] for r in rows] == ["answered", "error", "answered"]
    assert rows[0]["cited"] == [1] and rows[0]["commit"] == "abc123" and rows[0]["label"] == "now"
    assert len(rows[0]["contexts"]) == 2 and summary["remaining"] == 1

    pipe2 = FakePipeline([answered("Retry worked [Source 1].")])
    collect(pipe2, questions, out, "now", "abc123", delay=0, sleep=lambda s: None)
    assert pipe2.calls == ["q1"]                                  # only the failed one again


def test_rate_limit_waits_then_retries(tmp_path):
    waits = []
    pipe = FakePipeline([RuntimeError("RateLimitError: 429"), answered("ok [Source 1].")])
    collect(pipe, [{"question": "q", "category": "", "ground_truth": ""}],
            tmp_path / "a.jsonl", "now", "x", delay=0, wait_s=30, sleep=waits.append)
    assert waits == [30] and len(pipe.calls) == 2


def test_stops_after_errors_in_a_row(tmp_path):
    questions = [{"question": f"q{i}", "category": "", "ground_truth": ""} for i in range(5)]
    pipe = FakePipeline([ValueError("x")] * 5)
    summary = collect(pipe, questions, tmp_path / "a.jsonl", "now", "x", delay=0,
                      max_errors=2, sleep=lambda s: None)
    assert summary["stopped_early"] and len(pipe.calls) == 2
