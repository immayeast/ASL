"""Typed tool registry. Tools are the only way the agent can affect anything."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel


class ToolOutput(BaseModel):
    """Base for tool outputs; every output carries a short human-readable summary."""

    summary: str


@dataclass
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[ToolOutput]
    handler: Callable[[Any, BaseModel], ToolOutput]  # (run_context, validated_args) -> output
    idempotent: bool = True
    max_retries: int = 1
    timeout_s: float | None = None
    terminal: bool = False  # ends the decision loop when it succeeds
    consumes_recognition: bool = False
    tags: list[str] = field(default_factory=list)

    def json_schema(self) -> dict:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        schema["additionalProperties"] = False
        schema.setdefault("properties", {})
        return _inline_refs(schema)


def _inline_refs(schema: dict) -> dict:
    """Inline $defs so provider tool schemas are self-contained."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return walk(dict(defs[name]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(name)
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self, names: list[str] | None = None) -> list[ToolSpec]:
        return [self._tools[n] for n in (names or self._tools) if n in self._tools]
