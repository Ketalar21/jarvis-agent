"""Terminal client: `jarvis "task"` for one shot, or `jarvis` for a chat session."""
import asyncio
import json
import sys

from .agent import Agent
from .config import settings
from .llm import make_llm
from .llm.base import ToolCall
from .memory import MemoryStore, ollama_embedder
from .tools import ToolRegistry, default_tools
from .tools.memory_tools import memory_tools

DIM, CYAN, GREEN, RED, RESET = "\033[2m", "\033[36m", "\033[32m", "\033[31m", "\033[0m"


async def ask_approval(call: ToolCall) -> bool:
    ans = await asyncio.to_thread(input, f"\n{RED}Allow {call.name}({json.dumps(call.input)[:200]})? [y/N] {RESET}")
    return ans.strip().lower() in ("y", "yes", "da")


async def run_once(agent: Agent, msg: str) -> None:
    async for ev in agent.run(msg):
        d = ev.data
        if ev.type == "memory":
            print(f"{DIM}  memories: {', '.join('#%d' % m['id'] for m in d['items'])}{RESET}")
        elif ev.type == "step":
            print(f"{DIM}· step {d['step']}{RESET}")
        elif ev.type == "thinking":
            print(f"{DIM}  thinking: {d['text'][:400]}{RESET}")
        elif ev.type == "text":
            print(f"{DIM}  {d['text']}{RESET}")
        elif ev.type == "tool_call":
            print(f"{CYAN}  → {d['name']}({json.dumps(d['input'], ensure_ascii=False)[:160]}){RESET}")
        elif ev.type == "tool_result":
            mark = f"{RED}✗" if d["is_error"] else f"{GREEN}✓"
            print(f"  {mark} {d['name']} ({d['ms']} ms){RESET} {DIM}{d['preview'][:120]!r}{RESET}")
        elif ev.type == "error":
            print(f"{RED}error: {d['message']}{RESET}")
        elif ev.type == "final":
            print(f"\n{d['text']}\n{DIM}[tokens in/out: {d['usage']['input_tokens']}/{d['usage']['output_tokens']}]{RESET}")


def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    store = MemoryStore(settings.db_path, ollama_embedder(settings.ollama_url, settings.embed_model))
    agent = Agent(
        make_llm(settings), ToolRegistry(default_tools(settings.workspace) + memory_tools(store)),
        max_steps=settings.max_steps, approver=ask_approval, memory=store,
    )
    if len(sys.argv) > 1:
        asyncio.run(run_once(agent, " ".join(sys.argv[1:])))
        return
    print(f"Jarvis ({agent.llm.name}). Ctrl+C to exit.")

    async def chat_loop():  # one event loop for the whole session
        while True:
            try:
                msg = (await asyncio.to_thread(input, "\n> ")).strip()
            except EOFError:
                return
            if msg:
                await run_once(agent, msg)

    try:
        asyncio.run(chat_loop())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
