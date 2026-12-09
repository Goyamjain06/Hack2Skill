"""Gemini client: model fallback, dead-model memory, retries and caching (no network)."""

import threading
import types as pytypes

from google.genai import types

from research_desk.agents.llm import LLMClient
from research_desk.config import LLMConfig


class FakeModels:
    def __init__(self, script):
        self.script = script  # model -> list of outcomes ("ok" or an error message)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, config.thinking_config is not None))
        outcome = self.script[model].pop(0) if self.script[model] else "ok"
        if outcome != "ok":
            raise RuntimeError(outcome)
        meta = pytypes.SimpleNamespace(prompt_token_count=10, candidates_token_count=5)
        return pytypes.SimpleNamespace(text='{"claims": []}', usage_metadata=meta)


def client_with(script):
    llm = LLMClient(api_key=None, config=LLMConfig(models=("model-a", "model-b")))
    fake = FakeModels(script)
    llm._client = pytypes.SimpleNamespace(models=fake)
    llm._types = types
    return llm, fake


def test_missing_model_is_skipped_and_remembered(monkeypatch):
    monkeypatch.setattr("research_desk.agents.llm.time.sleep", lambda s: None)
    llm, fake = client_with({"model-a": ["404 NOT_FOUND"], "model-b": []})
    assert llm.generate_json("sys", "p1") == {"claims": []}
    assert llm.model == "model-b"
    llm.generate_json("sys", "p2")
    assert [m for m, _ in fake.calls] == ["model-a", "model-b", "model-b"]  # model-a not retried


def test_timeouts_are_retried_then_succeed(monkeypatch):
    monkeypatch.setattr("research_desk.agents.llm.time.sleep", lambda s: None)
    llm, fake = client_with({"model-a": ["504 DEADLINE_EXCEEDED", "ok"], "model-b": []})
    assert llm.generate_json("sys", "p") == {"claims": []}
    assert [m for m, _ in fake.calls] == ["model-a", "model-a"]


def test_unsupported_thinking_setting_is_dropped(monkeypatch):
    llm, fake = client_with({"model-a": ["400 INVALID_ARGUMENT: thinking_level is not supported"], "model-b": []})
    assert llm.generate_json("sys", "p") == {"claims": []}
    assert fake.calls == [("model-a", True), ("model-a", False)]


def test_identical_prompts_are_served_from_cache():
    llm, fake = client_with({"model-a": [], "model-b": []})
    llm.generate_json("sys", "same")
    llm.generate_json("sys", "same")
    assert len(fake.calls) == 1 and llm.usage["cached"] == 1


def test_concurrent_sessions_do_not_wait_for_each_other():
    """The client's lock only guards counters and the cache, never the network call itself."""
    both_inside = threading.Barrier(2, timeout=5)

    class SlowModels(FakeModels):
        def generate_content(self, model, contents, config):
            both_inside.wait()  # fails (BrokenBarrierError) if the calls were serialised
            return super().generate_content(model, contents, config)

    llm, _ = client_with({"model-a": [], "model-b": []})
    llm._client = pytypes.SimpleNamespace(models=SlowModels({"model-a": [], "model-b": []}))
    results = []
    threads = [threading.Thread(target=lambda p=p: results.append(llm.generate_json("sys", p))) for p in ("judge-1", "judge-2")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert results == [{"claims": []}, {"claims": []}]
    assert llm.usage["calls"] == 2 and llm.usage["failures"] == 0
