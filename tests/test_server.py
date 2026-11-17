import json

from fastapi.testclient import TestClient

from jarvis import server
from jarvis.agent import Agent
from jarvis.llm.base import LLMResponse, ToolCall
from jarvis.llm.fake import FakeLLM
from jarvis.tools import ToolRegistry

from .test_agent import ADD


def events(resp):
    return [json.loads(line[6:]) for line in resp.text.split("\n\n") if line.startswith("data: ")]


def test_chat_streams_events_and_keeps_session(monkeypatch):
    script = [
        LLMResponse(text="", tool_calls=[ToolCall("t1", "add", {"a": 2, "b": 2})], stop="tool_use"),
        LLMResponse(text="4", tool_calls=[], stop="end"),
        LLMResponse(text="still here", tool_calls=[], stop="end"),
    ]
    llm = FakeLLM(script)
    from jarvis.memory import MemoryStore
    monkeypatch.setattr(server, "store", MemoryStore(":memory:"))
    monkeypatch.setattr(server, "new_agent", lambda history=None: Agent(llm, ToolRegistry([ADD]), history=history))
    server.sessions.clear()
    c = TestClient(server.app)

    evs = events(c.post("/chat", json={"message": "2+2"}))
    assert [e["type"] for e in evs] == ["session", "step", "tool_call", "tool_result", "step", "final"]
    sid = evs[0]["session_id"]

    evs2 = events(c.post("/chat", json={"message": "again", "session_id": sid}))
    assert evs2[-1]["text"] == "still here"
    assert len(llm.calls[-1]) == 5  # model saw the earlier turn: same session

    # simulate a server restart: live agents gone, conversation comes back from the DB
    saved = server.store.load_history(sid)
    assert len(saved) == 6 and saved[0]["content"] == "2+2"
    server.sessions.clear()
    llm.script.append(LLMResponse(text="resumed", tool_calls=[], stop="end"))
    evs3 = events(c.post("/chat", json={"message": "after restart", "session_id": sid}))
    assert evs3[-1]["text"] == "resumed" and len(llm.calls[-1]) == 7

    assert c.delete(f"/sessions/{sid}").json() == {"deleted": True}
    assert "Jarvis" in c.get("/").text
