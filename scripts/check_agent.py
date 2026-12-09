"""Check that the conversation agent reaches its language model, without starting the app.

  backend/.venv/bin/python scripts/check_agent.py

Reads .env like the app does, says which provider and model it would use (never the key), asks the model for the
call's opening and for a reply to a signed HELLO, and prints what came back or the exact error. When a reply in the
app reads "offline replies (fallback)", this says why.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(BACKEND.parent / ".env")
load_dotenv(BACKEND / ".env")

from app.agent.conversation import ConversationAgent, UserInput, UtteranceSign  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm.providers import build_provider  # noqa: E402
from app.vision.recognizer import load_vocabulary  # noqa: E402


def main() -> int:
    settings = get_settings()
    provider = build_provider(settings, conversation=True)
    if provider is None:
        print(f"No language model: ASL_LLM_PROVIDER={settings.llm_provider}, and no usable API key was found in "
              f"{BACKEND.parent / '.env'} or {BACKEND / '.env'}.")
        print("Set ASL_LLM_PROVIDER=workshop and WORKSHOP_TOKEN=... (or ASL_LLM_PROVIDER=openrouter and OPENROUTER_API_KEY=sk-or-...) there, then restart the app.")
        return 1
    print(f"Provider: {provider.name}, model: {getattr(provider, 'model', '?')}")
    key = getattr(provider, "api_key", "")
    if provider.name == "openrouter":  # what the key looks like, never the key itself
        problems = [p for p, bad in (
            ("it does not start with sk-or-v1-", not key.startswith("sk-or-v1-")),
            ("it contains spaces", " " in key),
            ("it contains quotes", any(q in key for q in "\"'")),
            ("it is still the placeholder from the instructions", "..." in key or "your key" in key.lower()),
            ("it is shorter than an OpenRouter key", len(key) < 60)) if bad]
        print(f"OPENROUTER_API_KEY: {len(key)} characters" + (f"; looks wrong: {', '.join(problems)}" if problems else ", looks like an OpenRouter key"))
    if provider.name == "workshop":  # the run's details, never the token
        try:
            boot = provider.refresh()
        except Exception as e:  # noqa: BLE001 - the point is to show any failure
            print(f"Workshop bootstrap failed: {type(e).__name__}: {e}")
            return 1
        sel = (boot.get("inference") or {}).get("selection") or {}
        print(f"Workshop run: {boot.get('runId')}, expires {boot.get('expiresAt')}, usage {boot.get('usage')}")
        print(f"Selected model: {sel.get('modelId')} (profile {sel.get('profileId')})")
        print("The test call below spends a little of the workshop allowance.")
    agent = ConversationAgent(load_vocabulary(str(settings.vocabulary_path)), provider)
    ok = True
    t0 = time.perf_counter()
    try:
        call = provider.choose_tool(agent._system(), "The call has just started. Say hello by calling the reply tool.",
                                    [{"name": "reply", "description": "Answer the signer.",
                                      "schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}])
        print(f"Model answered in {time.perf_counter() - t0:.1f} s with a {call.name} call: {call.arguments}")
    except Exception as e:  # noqa: BLE001 - the point is to show any failure
        ok = False
        print(f"The model call failed after {time.perf_counter() - t0:.1f} s: {type(e).__name__}: {e}")
    if ok:
        hello = agent.turn(UserInput(1, "signs", [UtteranceSign(1, "accepted", "HELLO", "Hello", 0.9, [])]))
        print(f"Signed HELLO -> {hello.text!r} ({hello.agent}{', fallback: ' + hello.fallback_reason if hello.fallback_reason else ''})")
        ok = hello.fallback_reason is None
    print("The agent is talking to the model." if ok else "The app would answer with offline replies; see the error above.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
