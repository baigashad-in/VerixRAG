"""LLM_REASONING_EFFORT: passed to the answer model only when set."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from src.config import reset_settings
from src.generation import generator as gen_module
from src.generation.generator import RAGGenerator
from src.observability.tracing import TraceStore, start_trace
from src.tests import fakes
from src.tests.test_ttft import stream

CHUNKS = [SimpleNamespace(content="Express shipping costs $15.", chunk_id=1,
                          metadata={"filename": "shipping.md", "source": "shipping.md",
                                    "section": "Express"})]


@pytest.fixture
def effort(monkeypatch):
    monkeypatch.setattr(RAGGenerator, "_groq_keys", ["k1"])
    monkeypatch.setattr(RAGGenerator, "_key_counter", 0)

    def set_effort(value: str):
        monkeypatch.setenv("LLM_REASONING_EFFORT", value)
        reset_settings()
    yield set_effort
    monkeypatch.setenv("LLM_REASONING_EFFORT", "")
    reset_settings()


def calls_to(monkeypatch, streamed=False):
    calls = []

    def fake(model, messages, temperature, api_key=None, **kwargs):
        calls.append(kwargs)
        return stream("ok [Source 1].") if streamed else fakes.fake_completion("ok [Source 1].")
    monkeypatch.setattr(gen_module, "completion", fake)
    return calls


def llm_span(question="q", gen=None):
    store = TraceStore(maxlen=5, log_path="")
    with start_trace("chat", store=store) as trace:
        (gen or RAGGenerator()).generate(question, CHUNKS)
    return next(s for s in trace.spans if s["name"] == "generation.llm")


def test_unset_sends_nothing(effort, monkeypatch):
    calls = calls_to(monkeypatch)
    span = llm_span()
    assert calls == [{}] and span["attrs"]["reasoning_effort"] == "default"


@pytest.mark.parametrize("streamed", [False, True])
def test_set_value_is_sent_and_traced(effort, monkeypatch, streamed):
    effort("LOW")                                            # case-insensitive
    calls = calls_to(monkeypatch, streamed)
    span = llm_span(gen=RAGGenerator(stream=streamed))
    assert calls[0]["reasoning_effort"] == "low"
    assert span["attrs"]["reasoning_effort"] == "low"


def test_invalid_value_fails_loudly(effort, monkeypatch):
    effort("fast")
    calls_to(monkeypatch)
    with pytest.raises(ValueError, match="LLM_REASONING_EFFORT"):
        RAGGenerator().generate("q", CHUNKS)


def test_litellm_puts_it_in_the_groq_request(effort, monkeypatch):
    """Guards against litellm dropping the parameter for Groq."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            data = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "ok [Source 1]."}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    effort("low")
    real = gen_module.completion
    monkeypatch.setattr(gen_module, "completion", lambda **kw: real(
        api_base=f"http://127.0.0.1:{server.server_port}/openai/v1", **kw))
    try:
        RAGGenerator().generate("q", CHUNKS)
    finally:
        server.shutdown()
    assert bodies[0]["reasoning_effort"] == "low"
    assert bodies[0]["model"] == "openai/gpt-oss-120b"
