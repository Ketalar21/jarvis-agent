from jarvis.agent import Agent
from jarvis.llm.base import LLMResponse, ToolCall
from jarvis.llm.fake import FakeLLM
from jarvis.tools import Permission, Tool, ToolRegistry


def add(a: int, b: int) -> str:
    return str(a + b)


ADD = Tool(
    name="add", description="add two ints",
    input_schema={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
    fn=add,
)


async def collect(agent, msg):
    return [e async for e in agent.run(msg)]


async def test_tool_call_then_answer():
    llm = FakeLLM([
        LLMResponse(text="", tool_calls=[ToolCall("t1", "add", {"a": 2, "b": 3})], stop="tool_use"),
        LLMResponse(text="It's 5.", tool_calls=[], stop="end"),
    ])
    agent = Agent(llm, ToolRegistry([ADD]))
    events = await collect(agent, "2+3?")
    types = [e.type for e in events]
    assert types == ["step", "tool_call", "tool_result", "step", "final"]
    assert events[-1].data["text"] == "It's 5."
    # the second model call saw the tool result
    last_hist = llm.calls[1]
    assert last_hist[-1]["role"] == "tool_results"
    assert last_hist[-1]["results"][0]["content"] == "5"


async def test_parallel_calls_return_in_one_message():
    llm = FakeLLM([
        LLMResponse(text="", tool_calls=[ToolCall("a", "add", {"a": 1, "b": 1}), ToolCall("b", "add", {"a": 2, "b": 2})], stop="tool_use"),
        LLMResponse(text="done", tool_calls=[], stop="end"),
    ])
    agent = Agent(llm, ToolRegistry([ADD]))
    await collect(agent, "x")
    results = [m for m in agent.history if m["role"] == "tool_results"]
    assert len(results) == 1 and [r["content"] for r in results[0]["results"]] == ["2", "4"]


async def test_bad_input_and_unknown_tool_go_back_as_errors():
    llm = FakeLLM([
        LLMResponse(text="", tool_calls=[ToolCall("a", "add", {"a": "x", "b": 1}), ToolCall("b", "nope", {})], stop="tool_use"),
        LLMResponse(text="ok", tool_calls=[], stop="end"),
    ])
    agent = Agent(llm, ToolRegistry([ADD]))
    events = await collect(agent, "x")
    errs = [e.data for e in events if e.type == "tool_result"]
    assert all(e["is_error"] for e in errs)


async def test_dangerous_tool_needs_approval():
    ran = []
    danger = Tool(name="send_email", description="send", input_schema={"type": "object", "properties": {}},
                  fn=lambda: ran.append(1) or "sent", permission=Permission.DANGEROUS)
    script = lambda: [
        LLMResponse(text="", tool_calls=[ToolCall("a", "send_email", {})], stop="tool_use"),
        LLMResponse(text="ok", tool_calls=[], stop="end"),
    ]
    denied = Agent(FakeLLM(script()), ToolRegistry([danger]))  # default approver denies
    await collect(denied, "x")
    assert ran == []

    async def yes(_):
        return True
    allowed = Agent(FakeLLM(script()), ToolRegistry([danger]), approver=yes)
    await collect(allowed, "x")
    assert ran == [1]


async def test_unkept_promise_gets_one_nudge():
    llm = FakeLLM([
        LLMResponse(text="Formula e H. Voi calcula valoarea entropiei.", tool_calls=[], stop="end"),
        LLMResponse(text="", tool_calls=[ToolCall("t", "add", {"a": 1, "b": 1})], stop="tool_use"),
        LLMResponse(text="Voi calcula din nou.", tool_calls=[], stop="end"),  # second promise: no more nudges
    ])
    agent = Agent(llm, ToolRegistry([ADD]))
    events = await collect(agent, "x")
    assert events[-1].type == "final" and events[-1].data["text"] == "Voi calcula din nou."
    assert sum(1 for m in agent.history if m["role"] == "user") == 2  # original + one nudge


async def test_empty_answer_after_nudge_falls_back_to_earlier_text():
    llm = FakeLLM([
        LLMResponse(text="Formula e log10(30!)+1. Voi calcula valoarea.", tool_calls=[], stop="end"),
        LLMResponse(text="", tool_calls=[], stop="end"),  # what qwen2.5:7b actually does after a nudge
    ])
    events = await collect(Agent(llm, ToolRegistry([ADD])), "x")
    assert events[-1].data["text"].startswith("Formula e log10")


async def test_normal_answer_is_not_nudged():
    agent = Agent(FakeLLM([LLMResponse(text="Entropia este 1.75 biți.", tool_calls=[], stop="end")]), ToolRegistry([ADD]))
    events = await collect(agent, "x")
    assert [e.type for e in events] == ["step", "final"]


async def test_max_steps_stops_runaway_loop():
    loop_forever = [LLMResponse(text="", tool_calls=[ToolCall(str(i), "add", {"a": 1, "b": 1})], stop="tool_use") for i in range(10)]
    agent = Agent(FakeLLM(loop_forever), ToolRegistry([ADD]), max_steps=3)
    events = await collect(agent, "x")
    assert events[-1].type == "final" and "3 steps" in events[-1].data["text"]


async def test_tool_timeout():
    import time
    slow = Tool(name="slow", description="", input_schema={"type": "object", "properties": {}}, fn=lambda: time.sleep(2), timeout_s=0.2)
    res = await slow.run({})
    assert res.is_error and "timed out" in res.content


async def test_python_exec_tool(tmp_path):
    from jarvis.tools.builtin import make_python_exec
    out = make_python_exec(tmp_path)("print(6*7)")
    assert "exit=0" in out and "42" in out
