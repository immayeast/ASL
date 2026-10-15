"""Tool executor: validation, timeouts, error normalization and safe retries."""
from __future__ import annotations

import concurrent.futures as cf
import logging
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from .registry import ToolOutput, ToolRegistry

log = logging.getLogger(__name__)

# One shared pool; a timed-out tool thread is abandoned (its result discarded), never awaited.
_POOL = cf.ThreadPoolExecutor(max_workers=8, thread_name_prefix="tool")


class ToolError(Exception):
    """Raised by tools for expected failures. ``retryable`` marks transient errors."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: ToolOutput | None
    error: dict[str, Any] | None
    attempts: int
    duration_ms: float
    args: dict[str, Any]

    def as_dict(self) -> dict:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "output": self.output.model_dump() if self.output else None,
            "error": self.error,
            "attempts": self.attempts,
            "duration_ms": round(self.duration_ms, 1),
        }


class ToolExecutor:
    def __init__(self, registry: ToolRegistry, default_timeout_s: float):
        self.registry = registry
        self.default_timeout_s = default_timeout_s

    def execute(self, run_ctx: Any, name: str, raw_args: dict[str, Any] | None, deadline: float | None = None) -> ToolResult:
        start = time.monotonic()
        raw_args = dict(raw_args or {})
        try:
            spec = self.registry.get(name)
        except KeyError:
            return ToolResult(name, False, None, {"code": "unknown_tool", "message": f"No tool named '{name}'."}, 0, 0.0, raw_args)
        try:
            args: BaseModel = spec.input_model.model_validate(raw_args)
        except ValidationError as e:
            errs = [{"loc": list(x["loc"]), "msg": x["msg"]} for x in e.errors()]
            return ToolResult(name, False, None, {"code": "invalid_arguments", "message": "Arguments failed validation.", "details": errs}, 0, 0.0, raw_args)

        timeout = spec.timeout_s or self.default_timeout_s
        attempts = 0
        max_attempts = 1 + (spec.max_retries if spec.idempotent else 0)
        last_err: dict[str, Any] | None = None
        while attempts < max_attempts:
            attempts += 1
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.5:
                    last_err = {"code": "request_deadline", "message": "Request time budget exhausted.", "retryable": False}
                    break
                timeout = min(timeout, remaining)
            fut = _POOL.submit(spec.handler, run_ctx, args)
            try:
                out = fut.result(timeout=timeout)
                if not isinstance(out, spec.output_model):
                    out = spec.output_model.model_validate(out)
                return ToolResult(name, True, out, None, attempts, (time.monotonic() - start) * 1000, args.model_dump())
            except cf.TimeoutError:
                fut.cancel()
                last_err = {"code": "timeout", "message": f"Tool exceeded {timeout:.1f}s.", "retryable": True}
            except ToolError as e:
                last_err = {"code": e.code, "message": e.message, "retryable": e.retryable}
            except Exception as e:  # tool crash: normalized, never propagated
                log.exception("tool %s crashed", name)
                last_err = {"code": "tool_exception", "message": f"{type(e).__name__}: {e}", "retryable": False}
            if not last_err.get("retryable"):
                break
        return ToolResult(name, False, None, last_err, attempts, (time.monotonic() - start) * 1000, args.model_dump())
