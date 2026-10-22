"""LLM provider adapters used by the agent planner.

Only structured, numeric evidence and vocabulary labels are ever sent to a provider:
no video, images, landmarks, file names or user identifiers.

* AnthropicProvider - Claude via the official Anthropic Python SDK.
* OpenAIProvider - OpenAI models (GPT / ChatGPT API) via the chat-completions endpoint.
* OpenRouterProvider - any OpenRouter-hosted model via its OpenAI-compatible
  chat-completions endpoint.

Both chat-completions adapters use raw HTTP with httpx.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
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


class ChatCompletionsProvider(LLMProvider):
    """Shared adapter for OpenAI-style ``/chat/completions`` endpoints."""

    label = "chat completions"
    max_tokens_field = "max_tokens"

    def __init__(self, api_key: str, model: str, base_url: str, timeout_s: float):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def choose_tool(self, system: str, user: str, tools: list[dict]) -> ToolCall:
        body = {
            "model": self.model,
            self.max_tokens_field: 4000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["schema"]}} for t in tools],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers(), timeout=self.timeout_s)
        except httpx.HTTPError as e:
            raise ProviderError(f"connection error: {e}") from e
        if r.status_code != 200:
            raise ProviderError(f"{self.label} HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise ProviderError(f"unexpected response: {str(data)[:300]}") from e
        if msg.get("refusal"):
            raise ProviderError("model declined the request")
        calls = msg.get("tool_calls") or []
        if not calls:
            raise NoToolCall((msg.get("content") or "").strip())
        fn = calls[0]["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError as e:
            raise ProviderError(f"tool arguments were not valid JSON: {e}") from e
        return ToolCall(fn["name"], args, (msg.get("content") or "").strip(), data.get("model", self.model), data.get("usage") or {})


class OpenAIProvider(ChatCompletionsProvider):
    name = "openai"
    label = "OpenAI"
    # Current OpenAI models (reasoning models in particular) reject the older max_tokens field.
    max_tokens_field = "max_completion_tokens"


class OpenRouterProvider(ChatCompletionsProvider):
    name = "openrouter"
    label = "OpenRouter"

    def _headers(self) -> dict[str, str]:
        return {**super()._headers(), "X-Title": "ASL Bridge"}


def build_provider(settings: Settings, conversation: bool = False) -> LLMProvider | None:
    """The configured provider; ``conversation`` picks the conversation agent's model when one is set."""
    if conversation:
        settings = settings.model_copy(update={
            "anthropic_model": settings.conversation_anthropic_model or settings.anthropic_model,
            "openai_model": settings.conversation_openai_model or settings.openai_model,
            "openrouter_model": settings.conversation_openrouter_model or settings.openrouter_model})
    choice = settings.llm_provider
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if choice == "rule":
        return None
    if choice in ("auto", "anthropic") and anthropic_key:
        return AnthropicProvider(anthropic_key, settings.anthropic_model, settings.llm_timeout_s)
    if choice in ("auto", "openai") and openai_key:
        return OpenAIProvider(openai_key, settings.openai_model, settings.openai_base_url, settings.llm_timeout_s)
    if choice in ("auto", "openrouter") and openrouter_key:
        return OpenRouterProvider(openrouter_key, settings.openrouter_model, settings.openrouter_base_url, settings.llm_timeout_s)
    if choice != "auto":
        log.warning("LLM provider '%s' selected but its API key is not set; using the rule planner", choice)
    return None
