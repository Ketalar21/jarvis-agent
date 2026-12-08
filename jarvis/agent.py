"""The agent loop, written by hand:  think -> call tools -> observe -> repeat -> answer.

`Agent.run()` is an async generator of events, so a CLI, a web UI or a test can
watch every step live (the "thinking dots").
"""
import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable

from .llm.base import LLM, ToolCall
from .tools.base import Permission, ToolRegistry

SYSTEM_PROMPT = """You are Jarvis, a personal assistant that gets things done with tools.

How to work:
- First work out everything the task needs. A technical exercise usually has several parts; solve all of them, not just the first.
- Use tools to get facts and numbers instead of guessing. When several tool calls are independent, make them in the same turn.
- python_exec only shows what the script prints: print() every value you need. Do all calculations in ONE script when possible.
- Never say you will do something later ("I will run it again"): do it now with a tool, then answer.
- Base your answer on the tool results you actually got. Copy numbers exactly as the tool printed them.
- If a tool fails, read the error and try another approach; if the task can't be done, say so plainly.

How to answer:
- Answer in the user's language. Cite URLs for facts you got from the web.
- Write math in LaTeX: \\( ... \\) inline and \\[ ... \\] for displayed formulas.
- For technical exercises: give the formula, the substituted values, the result, and a one-line interpretation for each part. Use a short list or table where it helps.
- Don't paste the code you ran unless the user asks for it.

Memory:
- Relevant memories may appear in <memories> before the user's message. Use them naturally; don't recite them.
- When the user asks you to remember something, or shares a lasting fact about themselves, call remember.
- When the user asks you to forget something, recall it to get the id, then call forget."""

# Small models often end a turn with "I will now calculate..." and never call the tool.
# If the answer ends with such a promise, we push the model once to actually do it.
PROMISE = re.compile(
    r"\b(voi|o să|o sa|vom|urmează să|i will|i'll|let me|let's|now i)\b[^.\n]{0,80}"
    r"(calcul|rula|run|execut|caut|search|verific|check|comput|afi[sș]|determin|construi|build)",
    re.IGNORECASE,
)
NUDGE = ("You said you would do something but didn't call any tool. Do it now with the tools, "
         "then give the complete final answer with every part of the task. Don't describe plans.")

# Explicit "remember this" commands must not depend on the model choosing to call `remember`.
REMEMBER_CMD = re.compile(
    r"\b(?:[țt]ine(?:-?ți)? minte|re[țt]ine|memoreaz[ăa]|remember(?: that)?|note that)\b"
    r"(?:\s+(?:te rog|please|c[ăa]|that))*\s*[:,-]?\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)

# approval callback: (tool_call) -> True to allow
Approver = Callable[[ToolCall], Awaitable[bool]]


@dataclass
class Event:
    type: str   # step | thinking | text | tool_call | tool_result | final | error
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"type": self.type, **self.data}


async def deny_all(_: ToolCall) -> bool:
    return False


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: ToolRegistry,
        system: str = SYSTEM_PROMPT,
        max_steps: int = 15,
        approver: Approver = deny_all,
        memory=None,            # MemoryStore | None
        history: list[dict] | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.system = system
        self.max_steps = max_steps
        self.approver = approver
        self.memory = memory
        self.history: list[dict] = history or []
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    async def _exec(self, call: ToolCall) -> dict:
        tool = self.tools.get(call.name)
        if tool is None:
            return {"id": call.id, "name": call.name, "content": f"Unknown tool '{call.name}'", "is_error": True}
        if tool.permission == Permission.DANGEROUS and not await self.approver(call):
            return {"id": call.id, "name": call.name, "content": "The user declined this action.", "is_error": True}
        t0 = time.perf_counter()
        res = await tool.run(call.input)
        return {
            "id": call.id, "name": call.name, "content": res.content, "is_error": res.is_error,
            "ms": round((time.perf_counter() - t0) * 1000),
        }

    async def _with_memories(self, user_message: str) -> tuple[str, list]:
        """Auto-recall: put the most relevant memories next to the user's message.
        (Not in the system prompt, so the cached prompt prefix stays stable.)"""
        if not self.memory:
            return user_message, []
        hits = await asyncio.to_thread(self.memory.search, user_message, 5)
        if not hits:
            return user_message, []
        notes = "\n".join(f"- #{m.id}: {m.text}" for m in hits)
        return (f"<memories>\nThings you remember about the user (use only if relevant):\n{notes}\n</memories>\n\n"
                f"{user_message}"), hits

    def _last_text_this_run(self) -> str:
        for h in reversed(self.history):
            if h["role"] == "user" and not h["content"].startswith(NUDGE):
                return ""
            if h["role"] == "assistant" and (h.get("text") or "").strip():
                return h["text"]
        return ""

    async def _enforce_remember(self, user_message: str):
        """If the user explicitly said "remember ..." and the model never called `remember`
        during this run, save the fact ourselves."""
        if not self.memory or self.tools.get("remember") is None:
            return None
        message = user_message.strip()
        if message.endswith("?"):
            return None
        m = REMEMBER_CMD.match(message)
        if not m or len(m.group(1).strip()) < 3:
            return None
        # did the model already call remember in this run? (everything after the last real user msg)
        for h in reversed(self.history):
            if h["role"] == "user" and not h["content"].startswith(NUDGE):
                break
            if h["role"] == "assistant" and any(c.name == "remember" for c in h["tool_calls"]):
                return None
        return await asyncio.to_thread(self.memory.add, m.group(1).strip().rstrip("."))

    async def run(self, user_message: str) -> AsyncIterator[Event]:
        content, hits = await self._with_memories(user_message)
        if hits:
            yield Event("memory", {"items": [{"id": m.id, "text": m.text, "score": m.score} for m in hits]})
        self.history.append({"role": "user", "content": content})
        specs = self.tools.specs()
        nudged = False

        for step in range(1, self.max_steps + 1):
            yield Event("step", {"step": step})
            try:
                resp = await self.llm.complete(self.system, self.history, specs)
            except Exception as e:
                yield Event("error", {"message": f"{type(e).__name__}: {e}"})
                return
            for k in self.usage:
                self.usage[k] += resp.usage.get(k, 0)

            if resp.thinking:
                yield Event("thinking", {"text": resp.thinking})
            if resp.text and resp.tool_calls:
                yield Event("text", {"text": resp.text})

            self.history.append({"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls, "raw": resp.raw})

            if resp.stop == "pause":
                continue
            if resp.stop == "refusal":
                yield Event("final", {"text": resp.text or "The model declined this request.", "usage": self.usage})
                return
            if not resp.tool_calls and not nudged and resp.stop == "end" and PROMISE.search(resp.text[-300:]):
                nudged = True
                yield Event("text", {"text": resp.text})
                self.history.append({"role": "user", "content": NUDGE})
                continue
            if not resp.tool_calls:
                text = resp.text
                if not text.strip():
                    # Measured in evals: after a nudge, small models often return an empty message.
                    # Never return nothing: fall back to the last non-empty thing the model said this run.
                    text = self._last_text_this_run() or "(the model returned an empty answer)"
                if resp.stop == "max_tokens":
                    text += "\n\n[answer cut off: hit max_tokens]"
                saved = await self._enforce_remember(user_message)
                if saved:
                    yield Event("memory_saved", {"id": saved.id, "text": saved.text})
                yield Event("final", {"text": text, "usage": self.usage, "steps": step})
                return

            for c in resp.tool_calls:
                yield Event("tool_call", {"id": c.id, "name": c.name, "input": c.input})
            # independent calls run in parallel; all results go back in ONE message
            results = await asyncio.gather(*(self._exec(c) for c in resp.tool_calls))
            for r in results:
                yield Event("tool_result", {
                    "id": r["id"], "name": r["name"], "is_error": r["is_error"],
                    "preview": r["content"][:300], "ms": r.get("ms"),
                })
            self.history.append({
                "role": "tool_results",
                "results": [{k: r[k] for k in ("id", "name", "content", "is_error")} for r in results],
            })

        yield Event("final", {"text": f"Stopped after {self.max_steps} steps without finishing.", "usage": self.usage})
