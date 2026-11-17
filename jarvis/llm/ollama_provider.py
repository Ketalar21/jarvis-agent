"""Local model through Ollama's /api/chat (supports tool calling on models like qwen2.5, llama3.1)."""
import json
import uuid

import httpx

from .base import LLMResponse, ToolCall


class OllamaLLM:
    def __init__(self, model: str = "qwen2.5:7b", url: str = "http://localhost:11434",
                 num_ctx: int = 16384, temperature: float = 0.2):
        self.model = model
        self.url = url.rstrip("/")
        # Ollama's default context is small: long tool results get silently cut. Low temperature = fewer made-up facts.
        self.options = {"num_ctx": num_ctx, "temperature": temperature}
        self.name = f"ollama:{model}"

    @staticmethod
    def _to_messages(system: str, history: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": system}]
        for m in history:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msgs.append({
                    "role": "assistant",
                    "content": m.get("text") or "",
                    "tool_calls": [{"function": {"name": c.name, "arguments": c.input}} for c in m["tool_calls"]],
                })
            elif m["role"] == "tool_results":
                for r in m["results"]:
                    msgs.append({"role": "tool", "content": r["content"], "tool_name": r["name"]})
        return msgs

    async def complete(self, system: str, history: list[dict], tools: list[dict]) -> LLMResponse:
        payload = {
            "model": self.model,
            "stream": False,
            "options": self.options,
            "messages":self._to_messages(system, history),
            "tools": [
                {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                for t in tools
            ],
        }
        async with httpx.AsyncClient(timeout=300) as client:
            r = await client.post(f"{self.url}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
        msg = data.get("message", {})
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append(ToolCall(id=uuid.uuid4().hex[:12], name=fn.get("name", ""), input=args))
        return LLMResponse(
            text=(msg.get("content") or "").strip(),
            tool_calls=calls,
            stop="tool_use" if calls else "end",
            thinking=(msg.get("thinking") or "").strip(),
            usage={"input_tokens": data.get("prompt_eval_count", 0), "output_tokens": data.get("eval_count", 0)},
            model=self.model,
        )
