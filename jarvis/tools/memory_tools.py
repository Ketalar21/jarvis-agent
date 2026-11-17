"""remember / recall / forget: the agent manages its own long-term memory."""
from ..memory import MemoryStore
from .base import Permission, Tool


def memory_tools(store: MemoryStore) -> list[Tool]:
    def remember(fact: str) -> str:
        m = store.add(fact)
        return f"Saved as memory #{m.id}: {m.text}"

    def recall(query: str) -> str:
        hits = store.search(query, k=8, min_score=0.45)
        if not hits:
            return "No matching memories."
        return "\n".join(f"#{m.id} (score {m.score}): {m.text}" for m in hits)

    def forget(memory_id: int) -> str:
        return f"Deleted memory #{memory_id}." if store.delete(memory_id) else f"No memory #{memory_id}."

    return [
        Tool(
            name="remember",
            description=(
                "Save one durable fact about the user or their work for future conversations "
                "(preferences, background, projects, decisions). One short self-contained sentence per call. "
                "Use it when the user asks you to remember something or shares a lasting personal fact. "
                "Don't save passwords, keys or one-off details."
            ),
            input_schema={"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]},
            fn=remember, permission=Permission.WRITE,
        ),
        Tool(
            name="recall",
            description="Search long-term memory by meaning. Returns memory ids, scores and texts.",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            fn=recall,
        ),
        Tool(
            name="forget",
            description="Delete a memory by id (get ids with recall). Use when the user asks you to forget something or a fact is outdated.",
            input_schema={"type": "object", "properties": {"memory_id": {"type": "integer"}}, "required": ["memory_id"]},
            fn=forget, permission=Permission.WRITE,
        ),
    ]
