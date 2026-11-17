"""Claude via the official Anthropic SDK (Messages API, our own loop - no tool runner)."""
import anthropic

from .base import LLMResponse, ToolCall


class AnthropicLLM:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000):
        self.client = anthropic.AsyncAnthropic()  # reads ANTHROPIC_API_KEY or `ant auth login` profile
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}"

    @staticmethod
    def _to_messages(history: list[dict]) -> list[dict]:
        msgs = []
        for m in history:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                # replay native blocks unchanged (thinking blocks must round-trip as-is)
                content = m.get("raw")
                if content is None:
                    content = [{"type": "text", "text": m.get("text") or ""}]
                    content += [
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in m["tool_calls"]
                    ]
                msgs.append({"role": "assistant", "content": content})
            elif m["role"] == "tool_results":
                msgs.append({
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"], "is_error": r["is_error"]}
                        for r in m["results"]
                    ],
                })
        return msgs

    async def complete(self, system: str, history: list[dict], tools: list[dict]) -> LLMResponse:
        resp = await self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            messages=self._to_messages(history),
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort},
            # server-side fallback if a safety classifier declines the request
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        text, thinking, calls = [], [], []
        for b in resp.content:
            if b.type == "text":
                text.append(b.text)
            elif b.type == "thinking":
                thinking.append(getattr(b, "thinking", "") or "")
            elif b.type == "tool_use":
                calls.append(ToolCall(id=b.id, name=b.name, input=dict(b.input)))
        stop = {
            "end_turn": "end", "tool_use": "tool_use", "max_tokens": "max_tokens",
            "refusal": "refusal", "pause_turn": "pause", "stop_sequence": "end",
        }.get(resp.stop_reason, resp.stop_reason or "end")
        return LLMResponse(
            text="\n".join(text).strip(),
            tool_calls=calls,
            stop=stop,
            thinking="\n".join(t for t in thinking if t).strip(),
            raw=resp.content,
            usage={"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
            model=resp.model,
        )
