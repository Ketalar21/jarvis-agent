"""HTTP API. POST /chat streams agent events as Server-Sent Events (one JSON per line).
Conversations and memories live in SQLite, so they survive restarts."""
import json
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .agent import Agent
from .config import settings
from .llm import make_llm
from .memory import MemoryStore, ollama_embedder
from .tools import ToolRegistry, default_tools
from .tools.memory_tools import memory_tools

app = FastAPI(title="Jarvis")
store = MemoryStore(settings.db_path, ollama_embedder(settings.ollama_url, settings.embed_model))
sessions: dict[str, Agent] = {}   # live agents; the source of truth is the DB


def new_agent(history: list[dict] | None = None) -> Agent:
    tools = ToolRegistry(default_tools(settings.workspace) + memory_tools(store))
    return Agent(make_llm(settings), tools, max_steps=settings.max_steps, memory=store, history=history)


class ChatIn(BaseModel):
    message: str
    session_id: str | None = None


STATIC = Path(__file__).parent / "static"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    model = settings.anthropic_model if settings.provider == "anthropic" else settings.ollama_model
    return {"ok": True, "provider": settings.provider, "model": f"{settings.provider}:{model}",
            "sessions": len(sessions), "memories": len(store.all())}


@app.get("/memories")
def list_memories():
    return [{"id": m.id, "text": m.text, "created_at": m.created_at} for m in store.all()]


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: int):
    return {"deleted": store.delete(memory_id)}


@app.delete("/sessions/{sid}")
def delete_session(sid: str):
    existed = sessions.pop(sid, None) is not None or bool(store.load_history(sid))
    store.delete_session(sid)
    return {"deleted": existed}


@app.post("/chat")
async def chat(body: ChatIn):
    sid = body.session_id or uuid.uuid4().hex
    agent = sessions.get(sid)
    if agent is None:   # resume from the DB after a restart
        agent = sessions[sid] = new_agent(store.load_history(sid))

    async def stream():
        start = len(agent.history)
        yield f"data: {json.dumps({'type': 'session', 'session_id': sid})}\n\n"
        try:
            async for ev in agent.run(body.message):
                yield f"data: {json.dumps(ev.to_dict(), ensure_ascii=False, default=str)}\n\n"
        finally:
            store.save_history(sid, agent.history, start)

    return StreamingResponse(stream(), media_type="text/event-stream")
