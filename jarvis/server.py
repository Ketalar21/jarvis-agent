"""HTTP API. POST /chat streams agent events as Server-Sent Events (one JSON per line)."""
import json
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .agent import Agent
from .config import settings
from .llm import make_llm
from .tools import ToolRegistry, default_tools

app = FastAPI(title="Jarvis")
sessions: dict[str, Agent] = {}  # in-memory for now; Postgres in stage 3


def new_agent() -> Agent:
    return Agent(make_llm(settings), ToolRegistry(default_tools(settings.workspace)), max_steps=settings.max_steps)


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
    return {"ok": True, "provider": settings.provider, "model": f"{settings.provider}:{model}", "sessions": len(sessions)}


@app.delete("/sessions/{sid}")
def delete_session(sid: str):
    return {"deleted": sessions.pop(sid, None) is not None}


@app.post("/chat")
async def chat(body: ChatIn):
    sid = body.session_id or uuid.uuid4().hex
    agent = sessions.setdefault(sid, new_agent())

    async def stream():
        yield f"data: {json.dumps({'type': 'session', 'session_id': sid})}\n\n"
        async for ev in agent.run(body.message):
            yield f"data: {json.dumps(ev.to_dict(), ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
