"""Scripted model for tests and offline demos: returns pre-defined responses in order."""
from .base import LLMResponse


class FakeLLM:
    name = "fake"

    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    async def complete(self, system: str, history: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append([dict(m) for m in history])
        if not self.script:
            return LLMResponse(text="(script exhausted)", tool_calls=[], stop="end")
        return self.script.pop(0)
