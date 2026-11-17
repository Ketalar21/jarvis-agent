"""Provider-neutral types. The agent loop only talks to these, never to a vendor SDK directly.

Neutral history format (list of dicts):
  {"role": "user", "content": "text"}
  {"role": "assistant", "text": "...", "tool_calls": [ToolCall...], "raw": <provider native content>}
  {"role": "tool_results", "results": [{"id", "name", "content", "is_error"}]}
"""
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop: str                      # "end", "tool_use", "max_tokens", "refusal", "pause"
    thinking: str = ""             # readable reasoning summary, if the provider gives one
    raw: Any = None                # native content, replayed unchanged on the next request
    usage: dict = field(default_factory=dict)
    model: str = ""


class LLM(Protocol):
    name: str

    async def complete(self, system: str, history: list[dict], tools: list[dict]) -> LLMResponse: ...
