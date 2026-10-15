import time

from pydantic import BaseModel

from app.agent.tools.core import build_registry
from app.harness.executor import ToolError, ToolExecutor
from app.harness.registry import ToolOutput, ToolRegistry, ToolSpec


class In(BaseModel):
    x: int


class Out(ToolOutput):
    y: int


def _registry(handler, **kw):
    r = ToolRegistry()
    r.register(ToolSpec("t", "test", In, Out, handler, **kw))
    return r


def test_all_agent_tools_have_schemas():
    reg = build_registry()
    assert set(reg.names()) == {"check_input_quality", "inspect_frames", "inspect_segment", "run_recognition", "compare_candidates",
                                "request_clarification", "finalize_interpretation", "abstain"}
    for spec in reg.specs():
        sch = spec.json_schema()
        assert sch["type"] == "object" and sch["additionalProperties"] is False and "$defs" not in str(sch)


def test_validation_and_unknown_tool():
    ex = ToolExecutor(_registry(lambda rc, a: Out(summary="ok", y=a.x)), 1.0)
    assert ex.execute(None, "t", {"x": 2}).output.y == 2
    bad = ex.execute(None, "t", {"x": "not-int"})
    assert not bad.ok and bad.error["code"] == "invalid_arguments"
    extra = ex.execute(None, "nope", {})
    assert not extra.ok and extra.error["code"] == "unknown_tool"


def test_timeout_is_normalized_and_retried():
    calls = []

    def slow(rc, a):
        calls.append(1)
        time.sleep(0.5)
        return Out(summary="late", y=1)

    ex = ToolExecutor(_registry(slow, timeout_s=0.1, max_retries=1), 5.0)
    res = ex.execute(None, "t", {"x": 1})
    assert not res.ok and res.error["code"] == "timeout" and res.attempts == 2


def test_transient_error_retry_then_success():
    state = {"n": 0}

    def flaky(rc, a):
        state["n"] += 1
        if state["n"] == 1:
            raise ToolError("busy", "try again", retryable=True)
        return Out(summary="ok", y=a.x)

    res = ToolExecutor(_registry(flaky), 1.0).execute(None, "t", {"x": 3})
    assert res.ok and res.attempts == 2


def test_non_idempotent_tools_are_not_retried():
    state = {"n": 0}

    def flaky(rc, a):
        state["n"] += 1
        raise ToolError("busy", "try again", retryable=True)

    res = ToolExecutor(_registry(flaky, idempotent=False), 1.0).execute(None, "t", {"x": 3})
    assert not res.ok and res.attempts == 1


def test_crash_is_contained():
    def boom(rc, a):
        raise RuntimeError("kaboom")

    res = ToolExecutor(_registry(boom), 1.0).execute(None, "t", {"x": 1})
    assert not res.ok and res.error["code"] == "tool_exception" and "kaboom" in res.error["message"]


def test_request_deadline_stops_execution():
    res = ToolExecutor(_registry(lambda rc, a: Out(summary="ok", y=1)), 1.0).execute(None, "t", {"x": 1}, deadline=time.monotonic() - 1)
    assert not res.ok and res.error["code"] == "request_deadline"
