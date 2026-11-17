"""Tool registry: every tool has a JSON schema, a timeout and a permission level."""
import asyncio
import inspect
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable


class Permission(str, Enum):
    READ = "read"            # safe, runs automatically
    WRITE = "write"          # changes local state (files in workspace)
    DANGEROUS = "dangerous"  # outside world effects (email, delete...) -> needs human approval


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]
    permission: Permission = Permission.READ
    timeout_s: float = 30.0
    max_output_chars: int = 12_000

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}

    def validate(self, args: dict) -> str | None:
        """Minimal schema check: required keys present, no unknown keys, basic types."""
        if not isinstance(args, dict):
            return "arguments must be a JSON object"
        props = self.input_schema.get("properties", {})
        for key in self.input_schema.get("required", []):
            if key not in args:
                return f"missing required argument '{key}'"
        types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}
        for key, val in args.items():
            if key not in props:
                return f"unknown argument '{key}'"
            expected = types.get(props[key].get("type"))
            if expected and not isinstance(val, expected):
                return f"argument '{key}' must be {props[key]['type']}"
        return None

    async def run(self, args: dict) -> ToolResult:
        err = self.validate(args)
        if err:
            return ToolResult(f"Invalid input: {err}", is_error=True)
        try:
            if inspect.iscoroutinefunction(self.fn):
                coro: Awaitable = self.fn(**args)
            else:
                coro = asyncio.to_thread(self.fn, **args)
            out = await asyncio.wait_for(coro, timeout=self.timeout_s)
        except asyncio.TimeoutError:
            return ToolResult(f"Tool '{self.name}' timed out after {self.timeout_s}s", is_error=True)
        except Exception as e:  # tool failures go back to the model, they don't crash the agent
            return ToolResult(f"{type(e).__name__}: {e}", is_error=True)
        text = out if isinstance(out, str) else str(out)
        if len(text) > self.max_output_chars:
            text = text[: self.max_output_chars] + f"\n...[truncated, {len(text)} chars total]"
        return ToolResult(text)


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[dict]:
        # sorted -> deterministic tool list (keeps the prompt cache stable)
        return [self._tools[n].spec() for n in sorted(self._tools)]

    def __iter__(self):
        return iter(self._tools.values())
