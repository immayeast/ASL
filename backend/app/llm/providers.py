"""LLM provider adapters used by the agent planner.

Only structured, numeric evidence and vocabulary labels are ever sent to a provider:
no video, images, landmarks, file names or user identifiers.

* AnthropicProvider - Claude via the official Anthropic Python SDK.
* OpenRouterProvider - any OpenRouter-hosted model via its OpenAI-compatible
  chat-completions endpoint (raw HTTP with httpx).
* WorkshopProvider - the NYU workshop's model allowance, through its gateway's OpenAI-compatible
  chat-completions endpoint (raw HTTP with httpx).
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from ..config import Settings

log = logging.getLogger(__name__)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    text: str  # any visible text the model wrote alongside the call
    model: str
    usage: dict[str, Any]


class ProviderError(RuntimeError):
    pass


class NoToolCall(ProviderError):
    """The model answered in text instead of calling a tool; the caller can ask again."""

    def __init__(self, text: str = ""):
        super().__init__("model did not call a tool")
        self.text = text


class LLMProvider:
    name: str
    model: str

    def choose_tool(self, system: str, user: str, tools: list[dict]) -> ToolCall:  # pragma: no cover - interface
        raise NotImplementedError


def _openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["schema"]}} for t in tools]


def _tool_call(data: dict, model: str) -> ToolCall:
    """The first tool call in an OpenAI-style chat-completions response."""
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError(f"unexpected response: {str(data)[:300]}") from e
    calls = msg.get("tool_calls") or []
    if not calls:
        raise NoToolCall((msg.get("content") or "").strip())
    fn = calls[0]["function"]
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError as e:
        raise ProviderError(f"tool arguments were not valid JSON: {e}") from e
    return ToolCall(fn["name"], args, (msg.get("content") or "").strip(), data.get("model", model), data.get("usage") or {})


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str, timeout_s: float):
        import anthropic

        self.model = model
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=1)

    def choose_tool(self, system: str, user: str, tools: list[dict]) -> ToolCall:
        a = self._anthropic
        api_tools = [{"name": t["name"], "description": t["description"], "input_schema": t["schema"]} for t in tools]
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                system=system,
                tools=api_tools,
                # Forced tool choice is not supported on current models; the prompt requires one call.
                tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": user}],
            )
        except a.RateLimitError as e:
            raise ProviderError(f"rate limited: {e}") from e
        except a.APIStatusError as e:
            raise ProviderError(f"API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise ProviderError(f"connection error: {e}") from e
        if resp.stop_reason == "refusal":
            raise ProviderError("model declined the request")
        text = " ".join(b.text for b in resp.content if b.type == "text").strip()
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            raise NoToolCall(text)
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return ToolCall(calls[0].name, dict(calls[0].input), text, resp.model, usage)


class OpenRouterProvider(LLMProvider):
    name = "openrouter"

    def __init__(self, api_key: str, model: str, base_url: str, timeout_s: float):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def choose_tool(self, system: str, user: str, tools: list[dict]) -> ToolCall:
        body = {
            "model": self.model,
            "max_tokens": 4000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "tools": _openai_tools(tools),
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            # a live conversation: answer quickly, and keep the token budget for the reply (ignored by models
            # without reasoning)
            "reasoning": {"effort": "low", "exclude": True},
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "X-Title": "ASL Conversation Agent"}
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout_s)
        except httpx.HTTPError as e:
            raise ProviderError(f"connection error: {e}") from e
        if r.status_code != 200:
            raise ProviderError(f"OpenRouter HTTP {r.status_code}: {r.text[:300]}")
        return _tool_call(r.json(), self.model)

class WorkshopProvider(LLMProvider):
    """The workshop gateway: the model is whatever the run's bootstrap selected, and every model call carries its own
    operation ID so an uncertain call can be looked up instead of being paid for twice."""

    name = "workshop"
    CONTRACT = "workshop.app.v1"

    def __init__(self, token: str, base_url: str, timeout_s: float, client: Any = None):
        self.base_url = base_url.rstrip("/")
        self._token = token
        self._client = client or httpx.Client(timeout=timeout_s)
        self.bootstrap: dict[str, Any] | None = None

    @property
    def model(self) -> str:
        sel = ((self.bootstrap or {}).get("inference") or {}).get("selection") or {}
        return sel.get("modelId") or "workshop selection"

    def _headers(self, **extra: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "X-Workshop-Contract-Version": self.CONTRACT, **extra}

    def refresh(self) -> dict[str, Any]:
        """Fetch the run's bootstrap (access, expiry, usage, model selection); spends nothing."""
        try:
            r = self._client.get(f"{self.base_url}/v1/bootstrap", headers=self._headers())
        except httpx.HTTPError as e:
            raise ProviderError(f"workshop bootstrap connection error: {e}") from e
        if r.status_code != 200:
            raise ProviderError(f"workshop bootstrap HTTP {r.status_code}: {r.text[:300]}")
        self.bootstrap = r.json()
        return self.bootstrap

    def _expired(self) -> bool:
        exp = (self.bootstrap or {}).get("expiresAt")
        if not exp:
            return False
        try:
            when = datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
        except ValueError:
            return False
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return when <= datetime.now(timezone.utc)

    def _model_id(self) -> str:
        if self.bootstrap is None or self._expired() or self.model == "workshop selection":
            self.refresh()
        if self.model == "workshop selection":
            raise ProviderError("the workshop bootstrap has no inference.selection.modelId")
        return self.model

    def _lookup(self, op_id: str) -> dict | None:
        """The stored result of an operation, if the gateway has one."""
        try:
            r = self._client.get(f"{self.base_url}/v1/llm/operations/{op_id}", headers=self._headers())
        except httpx.HTTPError:
            return None
        if r.status_code != 200:
            return None
        try:
            data = r.json()
        except ValueError:
            return None
        for cand in (data, (data or {}).get("response"), (data or {}).get("result")):
            if isinstance(cand, dict) and "choices" in cand:
                return cand
        return None

    def choose_tool(self, system: str, user: str, tools: list[dict]) -> ToolCall:
        model = self._model_id()
        body = json.dumps({
            "model": model,
            "max_tokens": 4000,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "tools": _openai_tools(tools),
            "tool_choice": "auto",
        }).encode()  # serialized once: a retry sends identical bytes
        op_id = str(uuid.uuid4())
        profile = (((self.bootstrap or {}).get("inference") or {}).get("selection") or {}).get("profileId")
        headers = self._headers(**{"Content-Type": "application/json", "X-Workshop-Operation-ID": op_id,
                                   "X-Workshop-Attempt-Limit": "1", **({"X-Workshop-Expected-Profile": profile} if profile else {})})
        url = f"{self.base_url}/v1/llm/chat/completions"

        def send() -> tuple[httpx.Response | None, str]:
            try:
                r = self._client.post(url, content=body, headers=headers)
            except httpx.HTTPError as e:
                return None, f"connection error: {e}"
            if r.status_code >= 500:
                return None, f"workshop HTTP {r.status_code}: {r.text[:300]}"
            return r, ""

        r, err = send()
        if r is None:  # uncertain: the gateway may have run it already
            stored = self._lookup(op_id)
            if stored is not None:
                return _tool_call(stored, model)
            raise ProviderError(err)  # the broker owns retries
        if r.status_code != 200:
            raise ProviderError(f"workshop HTTP {r.status_code}: {r.text[:300]}")
        return _tool_call(r.json(), model)


def build_provider(settings: Settings, conversation: bool = False) -> LLMProvider | None:
    """The configured provider; ``conversation`` picks the conversation agent's model when one is set."""
    if conversation:
        settings = settings.model_copy(update={
            "anthropic_model": settings.conversation_anthropic_model or settings.anthropic_model,
            "openrouter_model": settings.conversation_openrouter_model or settings.openrouter_model})
    choice = settings.llm_provider
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    # hosted on the workshop platform: WORKSHOP_RUN_TOKEN + WORKSHOP_BROKER_URL; local: a development token and gateway
    workshop_token = next((os.environ[k].strip() for k in ("WORKSHOP_RUN_TOKEN", "WORKSHOP_DEVELOPMENT_TOKEN", "WORKSHOP_TOKEN")
                           if os.environ.get(k, "").strip()), "")
    workshop_url = next((os.environ[k].strip() for k in ("WORKSHOP_BROKER_URL", "WORKSHOP_DEVELOPMENT_URL")
                         if os.environ.get(k, "").strip()), settings.workshop_url)
    if choice == "rule":
        return None
    if choice in ("auto", "workshop") and workshop_token:
        return WorkshopProvider(workshop_token, workshop_url, settings.llm_timeout_s)
    if choice in ("auto", "anthropic") and anthropic_key:
        return AnthropicProvider(anthropic_key, settings.anthropic_model, settings.llm_timeout_s)
    if choice in ("auto", "openrouter") and openrouter_key:
        return OpenRouterProvider(openrouter_key, settings.openrouter_model, settings.openrouter_base_url, settings.llm_timeout_s)
    if choice != "auto":
        log.warning("LLM provider '%s' selected but its API key is not set; using the rule planner", choice)
    return None
