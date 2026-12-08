import pytest

from jarvis.agent import Agent
from jarvis.llm.base import LLMResponse, ToolCall
from jarvis.llm.fake import FakeLLM
from jarvis.memory import MemoryStore
from jarvis.tools import ToolRegistry
from jarvis.tools.memory_tools import memory_tools

# Tiny deterministic "embedding": a bag of topic words, so similar facts land close together.
TOPICS = ["etti", "student", "university", "python", "code", "pizza", "food", "music"]


def fake_embed(texts):
    out = []
    for t in texts:
        t = t.lower()
        v = [1.0 if w in t else 0.0 for w in TOPICS]
        out.append(v if any(v) else [0.01] * len(TOPICS))
    return out


def store():
    return MemoryStore(":memory:", embedder=fake_embed)


def test_add_search_delete():
    s = store()
    a = s.add("Emilian is a student at ETTI university")
    s.add("Emilian likes pizza food")
    hits = s.search("which university student?")
    assert hits and hits[0].id == a.id
    assert s.delete(a.id) and not s.delete(a.id)
    assert [m.text for m in s.all()] == ["Emilian likes pizza food"]


def test_near_duplicate_updates_instead_of_inserting():
    s = store()
    s.add("student at ETTI university")
    s.add("Student at ETTI University (year 3)")
    assert len(s.all()) == 1 and "year 3" in s.all()[0].text


def test_keyword_fallback_when_embedder_is_down():
    def broken(_):
        raise ConnectionError("ollama down")
    s = MemoryStore(":memory:", embedder=broken)
    s.add("Emilian codes in Python")
    assert s.search("what does he code in? python")[0].text == "Emilian codes in Python"


def test_history_roundtrip():
    s = store()
    hist = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "text": "", "tool_calls": [ToolCall("t1", "add", {"a": 1})], "raw": None},
        {"role": "tool_results", "results": [{"id": "t1", "name": "add", "content": "2", "is_error": False}]},
    ]
    s.save_history("abc", hist)
    back = s.load_history("abc")
    assert back[1]["tool_calls"][0] == ToolCall("t1", "add", {"a": 1})
    assert back[2] == hist[2]
    s.delete_session("abc")
    assert s.load_history("abc") == []


async def test_explicit_remember_is_enforced_when_model_ignores_it():
    s = store()
    agent = Agent(FakeLLM([LLMResponse(text="Ok!", tool_calls=[], stop="end")]), ToolRegistry(memory_tools(s)), memory=s)
    events = [e async for e in agent.run("  Tine minte te rog: am o placa video GTX 1660.")]
    assert [m.text for m in s.all()] == ["am o placa video GTX 1660"]
    assert any(e.type == "memory_saved" for e in events)


@pytest.mark.parametrize("message", [
    "Do you remember what I told you?",
    "Remember what I told you?  ",
    "The instructions say to remember the access code.",
    "  Ține minte ce ți-am zis?",
])
async def test_remember_fallback_ignores_questions_and_mentions(message):
    s = store()
    llm = FakeLLM([LLMResponse(text="Ok!", tool_calls=[], stop="end")])
    agent = Agent(llm, ToolRegistry(memory_tools(s)), memory=s)
    events = [event async for event in agent.run(message)]
    assert not s.all()
    assert not any(event.type == "memory_saved" for event in events)


async def test_no_double_save_when_model_remembers_itself():
    s = store()
    llm = FakeLLM([
        LLMResponse(text="", tool_calls=[ToolCall("r", "remember", {"fact": "Has a GTX 1660"})], stop="tool_use"),
        LLMResponse(text="Saved.", tool_calls=[], stop="end"),
    ])
    agent = Agent(llm, ToolRegistry(memory_tools(s)), memory=s)
    [e async for e in agent.run("Remember that I have a GTX 1660")]
    assert len(s.all()) == 1


async def test_agent_auto_recalls_and_can_remember():
    s = store()
    s.add("Emilian is a student at ETTI university")
    llm = FakeLLM([
        LLMResponse(text="", tool_calls=[ToolCall("r", "remember", {"fact": "Emilian likes music"})], stop="tool_use"),
        LLMResponse(text="Noted.", tool_calls=[], stop="end"),
    ])
    agent = Agent(llm, ToolRegistry(memory_tools(s)), memory=s)
    events = [e async for e in agent.run("I'm a university student, also remember I like music")]
    assert events[0].type == "memory"
    assert "<memories>" in llm.calls[0][0]["content"] and "ETTI" in llm.calls[0][0]["content"]
    assert any("music" in m.text for m in s.all())
