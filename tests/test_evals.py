from evals.graders import Trace, grade, numbers_in
from evals.run import run_task, summarize
from evals.tasks import TASKS
from jarvis.llm.base import LLMResponse, ToolCall
from jarvis.llm.fake import FakeLLM


def ok(answer, check, **kw):
    return grade(Trace(answer=answer, **kw), [check])[0]["passed"]


def test_number_formats():
    assert numbers_in("338,350 și 338 350 și 338.350") == ["338,350", "338 350", "338.350"]
    for a in ["338350", "338,350", "338 350", "338.350", "Suma este 338350."]:
        assert ok(a, {"type": "number", "value": 338350}), a
    assert not ok("338351", {"type": "number", "value": 338350})
    assert ok("H = 1,75 biți", {"type": "number", "value": 1.75, "tol": 0.001})
    assert ok("C ≈ 29.9 kbps", {"type": "number", "value": [29901.7, 29.9], "tol": 100})
    # the formatting bug we saw: digits right, separators wrong -> must FAIL
    assert not ok("126,765,060,022,822,940,149,670,320,537,6", {"type": "number", "value": 2**100})
    assert ok("1267650600228229401496703205376", {"type": "number", "value": 2**100})


def test_text_and_trace_checks():
    assert ok("Universitatea POLITEHNICA", {"type": "contains", "all": ["politehnica"]})
    assert ok("București", {"type": "contains", "any": ["bucuresti"]})        # diacritics folded
    assert not ok("o imagine cu pixeli", {"type": "not_contains", "words": ["pixel"]})
    assert ok("x", {"type": "tool_used", "name": "web_search"}, tool_calls=[{"name": "web_search", "input": {}}])
    assert not ok("x", {"type": "python_prints"}, tool_calls=[{"name": "python_exec", "input": {"code": "2**100"}}])
    assert ok(r"\( H = 1.75 \)", {"type": "latex"})
    assert ok("Un tranzistor este o componentă care amplifică", {"type": "romanian"})
    assert not ok("A transistor is a component that amplifies", {"type": "romanian"})
    assert not grade(Trace(answer="", error="boom"), [{"type": "latex"}])[0]["passed"]


def test_task_ids_unique_and_checks_known():
    from evals.graders import GRADERS
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids))
    assert all(c["type"] in GRADERS for t in TASKS for c in t["checks"])


async def test_run_task_end_to_end(tmp_path):
    task = {"id": "t", "category": "math", "prompt": "17*23?",
            "checks": [{"type": "number", "value": 391}, {"type": "python_prints"}]}
    llm = FakeLLM([
        LLMResponse(text="", tool_calls=[ToolCall("a", "python_exec", {"code": "print(17*23)"})], stop="tool_use"),
        LLMResponse(text="Rezultatul este 391.", tool_calls=[], stop="end"),
    ])
    r = await run_task(task, llm, embedder=None, workspace=tmp_path)
    assert r["passed"] and r["steps"] == 2 and r["tool_calls"][0]["name"] == "python_exec"
    s = summarize([r, {**r, "passed": False, "category": "web"}])
    assert s["pass_rate"] == 0.5 and s["by_category"] == {"math": "1/1", "web": "0/1"}
