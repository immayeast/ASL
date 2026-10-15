import json

import numpy as np
import pytest

from app.llm import providers as P
from app.vision.training import Sample, TrainingError, train_bundle


def _samples(signers=("a", "b", "c"), labels=("HELLO", "GOOD", "NO"), n=5, seed=0):
    rng = np.random.default_rng(seed)
    centers = {lbl: rng.normal(0, 1, 32) for lbl in labels}
    return [Sample(lbl, "sequence", (centers[lbl] + rng.normal(0, 0.4, 32)).astype(np.float32), sg)
            for sg in signers for lbl in labels for _ in range(n)]


def test_train_bundle_signer_independent_and_calibrated():
    b = train_bundle(_samples(), "unit")
    head = b["heads"]["sequence"]
    assert head["calibrated"] is True and head["temperature"] > 0
    m = head["metrics"]
    assert m["split"] == "signer_independent" and set(m["test_signers"]).isdisjoint(set("abc") - set(m["test_signers"]))
    p = head["model"].predict_proba(_samples(n=1, seed=1)[0].vector.reshape(1, -1))
    assert abs(p.sum() - 1) < 1e-6
    assert head["novelty_scale"] > 0


def test_train_requires_enough_samples():
    with pytest.raises(TrainingError):
        train_bundle(_samples(n=1), "unit")


def test_openrouter_adapter_parses_tool_call(monkeypatch):
    captured = {}

    class R:
        status_code = 200

        def json(self):
            return {"model": "x/y", "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    "choices": [{"message": {"content": "", "tool_calls": [{"function": {"name": "abstain", "arguments": json.dumps({"code": "low_confidence", "reason": "r"})}}]}}]}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.update(url=url, body=json, headers=headers)
        return R()

    monkeypatch.setattr(P.httpx, "post", fake_post)
    prov = P.OpenRouterProvider("key", "anthropic/claude", "https://openrouter.ai/api/v1", 5)
    call = prov.choose_tool("sys", "obs", [{"name": "abstain", "description": "d", "schema": {"type": "object", "properties": {}}}])
    assert call.name == "abstain" and call.arguments["code"] == "low_confidence"
    assert captured["url"].endswith("/chat/completions") and captured["headers"]["Authorization"] == "Bearer key"
    assert captured["body"]["tools"][0]["function"]["name"] == "abstain"


def test_openrouter_http_error(monkeypatch):
    class R:
        status_code = 401
        text = "bad key"

    monkeypatch.setattr(P.httpx, "post", lambda *a, **k: R())
    with pytest.raises(P.ProviderError):
        P.OpenRouterProvider("k", "m", "https://x", 1).choose_tool("s", "u", [])


def test_provider_selection(monkeypatch, settings):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = settings.model_copy(update={"llm_provider": "auto"})
    assert P.build_provider(s) is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert isinstance(P.build_provider(s), P.OpenRouterProvider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k2")
    assert isinstance(P.build_provider(s), P.AnthropicProvider)
    assert P.build_provider(s.model_copy(update={"llm_provider": "rule"})) is None
