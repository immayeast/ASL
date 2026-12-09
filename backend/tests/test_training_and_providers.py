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
    monkeypatch.delenv("WORKSHOP_TOKEN", raising=False)
    s = settings.model_copy(update={"llm_provider": "auto"})
    assert P.build_provider(s) is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert isinstance(P.build_provider(s), P.OpenRouterProvider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k2")
    assert isinstance(P.build_provider(s), P.AnthropicProvider)
    assert P.build_provider(s.model_copy(update={"llm_provider": "rule"})) is None


_TOOL = [{"name": "reply", "description": "d", "schema": {"type": "object", "properties": {}}}]
_COMPLETION = {"model": "m-1", "usage": {"prompt_tokens": 3},
               "choices": [{"message": {"content": "", "tool_calls": [{"function": {"name": "reply", "arguments": json.dumps({"text": "hi"})}}]}}]}
_BOOT = {"runId": "run-1", "expiresAt": "2999-01-01T00:00:00Z", "usage": {},
         "inference": {"selection": {"modelId": "m-1", "profileId": "p"}}}


class _Resp:
    def __init__(self, status, data=None):
        self.status_code, self._data, self.text = status, data, json.dumps(data)

    def json(self):
        return self._data


class _FakeClient:
    """httpx.Client stand-in: queued answers per (method, path suffix); records every request."""

    def __init__(self, boot=_BOOT, posts=(), ops=()):
        self.boot, self.posts, self.ops = boot, list(posts), list(ops)
        self.calls = []

    def get(self, url, headers=None):
        self.calls.append(("GET", url, headers, None))
        if url.endswith("/v1/bootstrap"):
            return _Resp(200, self.boot)
        return self.ops.pop(0)

    def post(self, url, content=None, headers=None):
        self.calls.append(("POST", url, headers, content))
        r = self.posts.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def posted(self):
        return [c for c in self.calls if c[0] == "POST"]


def _workshop(client):
    return P.WorkshopProvider("tok", "https://gw/api/development", 5, client=client)


def test_workshop_bootstrap_and_operation_ids():
    fc = _FakeClient(posts=[_Resp(200, _COMPLETION), _Resp(200, _COMPLETION)])
    prov = _workshop(fc)
    assert prov.model == "workshop selection"
    call = prov.choose_tool("s", "u", _TOOL)
    assert call.name == "reply" and call.arguments == {"text": "hi"} and prov.model == "m-1"
    prov.choose_tool("s", "u", _TOOL)
    posts = fc.posted()
    assert len([c for c in fc.calls if c[1].endswith("/v1/bootstrap")]) == 1
    ids = {h["X-Workshop-Operation-ID"] for _, _, h, _ in posts}
    assert len(ids) == 2
    for _, url, h, body in posts:
        assert url == "https://gw/api/development/v1/llm/chat/completions"
        assert h["Authorization"] == "Bearer tok" and h["X-Workshop-Contract-Version"] == "workshop.app.v1"
        sent = json.loads(body)
        assert sent["model"] == "m-1" and sent["stream"] is False and sent["tool_choice"] == "auto"


def test_workshop_5xx_uses_operation_result():
    fc = _FakeClient(posts=[_Resp(503, {"error": "busy"})], ops=[_Resp(200, {"status": "done", "response": _COMPLETION})])
    prov = _workshop(fc)
    assert prov.choose_tool("s", "u", _TOOL).arguments == {"text": "hi"}
    posts = fc.posted()
    assert len(posts) == 1
    assert fc.calls[-1][1].endswith(f"/v1/llm/operations/{posts[0][2]['X-Workshop-Operation-ID']}")


def test_workshop_connection_error_is_not_resent():
    """The broker owns retries (each call says X-Workshop-Attempt-Limit: 1): without a stored result, give up."""
    fc = _FakeClient(posts=[P.httpx.ConnectError("down"), _Resp(200, _COMPLETION)], ops=[_Resp(404, {})])
    prov = _workshop(fc)
    with pytest.raises(P.ProviderError):
        prov.choose_tool("s", "u", _TOOL)
    ((_, _, h, _),) = fc.posted()
    assert h["X-Workshop-Attempt-Limit"] == "1"


def test_build_provider_uses_the_hosted_run_token(monkeypatch, settings):
    monkeypatch.setenv("WORKSHOP_RUN_TOKEN", "run")
    monkeypatch.setenv("WORKSHOP_BROKER_URL", "http://broker.internal/api")
    prov = P.build_provider(settings.model_copy(update={"llm_provider": "auto"}))
    assert isinstance(prov, P.WorkshopProvider) and prov.base_url == "http://broker.internal/api" and prov._token == "run"


def test_workshop_missing_selection_raises():
    fc = _FakeClient(boot={"runId": "r", "inference": {}})
    prov = _workshop(fc)
    for expected_bootstraps in (1, 2):  # a cached bootstrap without a selection is refreshed before giving up
        with pytest.raises(P.ProviderError):
            prov.choose_tool("s", "u", _TOOL)
        assert len([c for c in fc.calls if c[1].endswith("/v1/bootstrap")]) == expected_bootstraps
    assert not fc.posted()


def test_build_provider_prefers_workshop(monkeypatch, settings):
    monkeypatch.setenv("WORKSHOP_TOKEN", "tok")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k2")
    assert isinstance(P.build_provider(settings.model_copy(update={"llm_provider": "auto"})), P.WorkshopProvider)
    assert isinstance(P.build_provider(settings.model_copy(update={"llm_provider": "workshop"})), P.WorkshopProvider)
    assert isinstance(P.build_provider(settings.model_copy(update={"llm_provider": "anthropic"})), P.AnthropicProvider)
