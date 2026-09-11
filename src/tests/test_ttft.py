"""LLM_STREAM_TTFT: internal streaming joins the answer and records time to first token."""

import json
from types import SimpleNamespace

import pytest

from src.generation import generator as gen_module
from src.generation.generator import RAGGenerator, _collect_stream
from src.observability.tracing import TraceStore, start_trace
from src.tests.test_llm_key_rotation import RateLimited

CHUNKS = [SimpleNamespace(content="Express shipping costs $15.", chunk_id=1,
                          metadata={"filename": "shipping.md", "source": "shipping.md",
                                    "section": "Express"})]


def delta(text=None, reasoning=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
        content=text, reasoning_content=reasoning))], usage=None)


def stream(*texts, usage=(1200, 40)):
    """Reasoning chunk, answer chunks, then a usage-only final chunk (include_usage)."""
    yield delta(reasoning="thinking")
    for text in texts:
        yield delta(text)
    yield SimpleNamespace(choices=[], usage=SimpleNamespace(
        prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=sum(usage)))


def test_collect_joins_answer_and_orders_timings():
    store = TraceStore(maxlen=5, log_path="")
    with start_trace("chat", store=store):
        response = _collect_stream(stream("Express costs ", "$15 [Source 1]."), started=0.0)
    assert response.choices[0].message.content == "Express costs $15 [Source 1]."
    assert response.usage.total_tokens == 1240
    assert response.first_chunk_ms <= response.ttft_ms
    assert response.request_ttft_ms is not None


def test_collect_without_answer_tokens_has_no_ttft():
    response = _collect_stream(iter([delta(reasoning="only thinking")]), started=0.0)
    assert response.choices[0].message.content == "" and response.ttft_ms is None
    assert response.first_chunk_ms is not None and response.request_ttft_ms is None


@pytest.fixture
def one_key(monkeypatch):
    monkeypatch.setattr(RAGGenerator, "_groq_keys", ["k1", "k2"])
    monkeypatch.setattr(RAGGenerator, "_key_counter", 0)
    monkeypatch.setattr(gen_module.time, "sleep", lambda s: None)


def test_streaming_generate_records_ttft_and_tokens(one_key, monkeypatch):
    calls = []

    def fake(model, messages, temperature, api_key=None, **kwargs):
        calls.append(kwargs)
        return stream("Express shipping costs $15 [Source 1].")
    monkeypatch.setattr(gen_module, "completion", fake)
    store = TraceStore(maxlen=5, log_path="")
    with start_trace("chat", store=store) as trace:
        response = RAGGenerator(stream=True).generate("Express cost?", CHUNKS)
    assert calls == [{"stream": True, "stream_options": {"include_usage": True}}]
    assert response.answer == "Express shipping costs $15 [Source 1]."
    assert response.usage["total_tokens"] == 1240 and trace.tokens["total"] == 1240
    assert {"ttft_ms", "first_chunk_ms", "request_ttft_ms"} <= set(trace.attrs)
    llm = next(s for s in trace.spans if s["name"] == "generation.llm")
    assert llm["attrs"]["ttft_ms"] == trace.attrs["ttft_ms"]
    json.dumps(trace.attrs)                                  # trace stays serialisable


def test_streaming_still_rotates_keys_on_rate_limit(one_key, monkeypatch):
    used = []

    def fake(model, messages, temperature, api_key=None, **kwargs):
        used.append(api_key)
        if api_key == "k1":
            raise RateLimited()
        return stream("ok [Source 1].")
    monkeypatch.setattr(gen_module, "completion", fake)
    response = RAGGenerator(stream=True).generate("q", CHUNKS)
    assert used == ["k1", "k2"] and response.answer == "ok [Source 1]."


def test_setting_off_keeps_the_plain_call(one_key, monkeypatch):
    from src.tests import fakes
    calls = []

    def fake(model, messages, temperature, api_key=None, **kwargs):
        calls.append(kwargs)
        return fakes.fake_completion("ok [Source 1].")
    monkeypatch.setattr(gen_module, "completion", fake)
    store = TraceStore(maxlen=5, log_path="")
    with start_trace("chat", store=store) as trace:
        RAGGenerator().generate("q", CHUNKS)                 # LLM_STREAM_TTFT=false in tests
    assert calls == [{}] and "ttft_ms" not in trace.attrs


def test_setting_on_is_read_per_call(one_key, monkeypatch):
    from src.config import reset_settings
    monkeypatch.setenv("LLM_STREAM_TTFT", "true")
    reset_settings()
    try:
        assert RAGGenerator()._streaming() is True
    finally:
        monkeypatch.setenv("LLM_STREAM_TTFT", "false")
        reset_settings()


def test_trace_report_prints_ttft(capsys):
    from scripts import trace_report
    traces = [{"kind": "chat", "trace_id": str(i), "started_at": "2026-11-13T10:00:00+00:00",
               "total_ms": 1500.0, "attrs": {"decision": "answered", "ttft_ms": 300.0 + i,
                                             "first_chunk_ms": 200.0, "request_ttft_ms": 900.0}}
              for i in range(3)]
    trace_report.report(traces, slowest=0)
    out = capsys.readouterr().out
    assert "Time to first answer token" in out and "model, answer token" in out
    assert "request start" in out and "p50 301.0" in out
