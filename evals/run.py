"""Run the eval set against a model and write a report.

  python -m evals.run                         # model from .env
  python -m evals.run --provider ollama --model qwen2.5:14b
  python -m evals.run --only math,memory --repeat 3
  python -m evals.run --compare evals/results/A.json evals/results/B.json
"""
import argparse
import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from jarvis.agent import Agent
from jarvis.config import settings
from jarvis.llm import make_llm
from jarvis.memory import MemoryStore, ollama_embedder
from jarvis.tools import ToolRegistry, default_tools
from jarvis.tools.memory_tools import memory_tools

from .graders import Trace, grade
from .tasks import TASKS

RESULTS = Path(__file__).parent / "results"


async def run_task(task: dict, llm, embedder, workspace: Path) -> dict:
    store = MemoryStore(":memory:", embedder)
    for fact in task.get("memories", []):
        store.add(fact)
    before = {m.id for m in store.all()}
    agent = Agent(llm, ToolRegistry(default_tools(workspace) + memory_tools(store)),
                  max_steps=settings.max_steps, memory=store)
    tr = Trace(answer="")
    t0 = time.perf_counter()
    usage = {}
    try:
        async for ev in agent.run(task["prompt"]):
            d = ev.data
            if ev.type == "tool_call":
                tr.tool_calls.append({"name": d["name"], "input": d["input"]})
            elif ev.type == "tool_result" and d["is_error"]:
                tr.tool_errors += 1
            elif ev.type == "step":
                tr.steps = d["step"]
            elif ev.type == "error":
                tr.error = d["message"]
            elif ev.type == "final":
                tr.answer, usage = d["text"], d.get("usage", {})
    except Exception as e:
        tr.error = f"{type(e).__name__}: {e}"
    tr.saved_memories = [m.text for m in store.all() if m.id not in before]
    checks = grade(tr, task["checks"])
    return {
        "id": task["id"], "category": task["category"], "passed": all(c["passed"] for c in checks),
        "checks": checks, "answer": tr.answer, "tool_calls": tr.tool_calls, "tool_errors": tr.tool_errors,
        "steps": tr.steps, "seconds": round(time.perf_counter() - t0, 1), "usage": usage, "error": tr.error,
    }


def summarize(results: list[dict]) -> dict:
    cats: dict[str, list[bool]] = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r["passed"])
    n = len(results)
    return {
        "pass_rate": round(sum(r["passed"] for r in results) / n, 3) if n else 0,
        "passed": sum(r["passed"] for r in results), "total": n,
        "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(cats.items())},
        "avg_seconds": round(sum(r["seconds"] for r in results) / n, 1) if n else 0,
        "avg_steps": round(sum(r["steps"] for r in results) / n, 2) if n else 0,
        "tokens_in": sum(r["usage"].get("input_tokens", 0) for r in results),
        "tokens_out": sum(r["usage"].get("output_tokens", 0) for r in results),
    }


def markdown(model: str, summary: dict, results: list[dict]) -> str:
    lines = [f"# Eval: {model}", "",
             f"**{summary['passed']}/{summary['total']} passed ({summary['pass_rate']:.0%})** · "
             f"avg {summary['avg_seconds']} s/task · avg {summary['avg_steps']} steps · "
             f"tokens {summary['tokens_in']} in / {summary['tokens_out']} out", "",
             "| Category | Passed |", "|---|---|"]
    lines += [f"| {c} | {v} |" for c, v in summary["by_category"].items()]
    lines += ["", "| Task | Result | Failed checks | Steps | s |", "|---|---|---|---|---|"]
    for r in results:
        failed = "; ".join(f"{c['check']}: {c['detail']}" for c in r["checks"] if not c["passed"])
        lines.append(f"| {r['id']} | {'✅' if r['passed'] else '❌'} | {failed.replace('|', '/')[:160]} | {r['steps']} | {r['seconds']} |")
    return "\n".join(lines) + "\n"


def compare(paths: list[str]) -> None:
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    print("| Task | " + " | ".join(r["model"] for r in runs) + " |")
    print("|---|" + "---|" * len(runs))
    ids = [t["id"] for t in runs[0]["results"]]
    for tid in ids:
        cells = []
        for r in runs:
            hit = [x for x in r["results"] if x["id"] == tid]
            cells.append("✅" if hit and hit[0]["passed"] else "❌")
        print(f"| {tid} | " + " | ".join(cells) + " |")
    print("| **pass rate** | " + " | ".join(f"**{r['summary']['pass_rate']:.0%}**" for r in runs) + " |")


async def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--only", help="comma-separated categories or task ids")
    ap.add_argument("--repeat", type=int, default=1, help="run each task N times (models are not deterministic)")
    ap.add_argument("--compare", nargs="+", metavar="RESULT_JSON")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
        return

    s = settings
    if a.provider:
        s = replace(s, provider=a.provider)
    if a.model:
        s = replace(s, **({"anthropic_model": a.model} if s.provider == "anthropic" else {"ollama_model": a.model}))
    llm = make_llm(s)
    embedder = ollama_embedder(s.ollama_url, s.embed_model)
    tasks = TASKS
    if a.only:
        keys = set(a.only.split(","))
        tasks = [t for t in TASKS if t["category"] in keys or t["id"] in keys]

    workspace = Path(s.workspace) / "eval"
    results = []
    print(f"Running {len(tasks)} tasks x{a.repeat} on {llm.name}\n")
    for t in tasks:
        for i in range(a.repeat):
            r = await run_task(t, llm, embedder, workspace)
            results.append(r)
            mark = "✅" if r["passed"] else "❌"
            why = "" if r["passed"] else "  ← " + "; ".join(c["check"] for c in r["checks"] if not c["passed"])
            print(f"{mark} {t['id']:<24} {r['steps']} steps {r['seconds']:>5}s{why}")

    summary = summarize(results)
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = llm.name.replace(":", "_").replace("/", "_")
    out = RESULTS / f"{stamp}-{name}"
    out.with_suffix(".json").write_text(json.dumps(
        {"model": llm.name, "summary": summary, "results": results}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    out.with_suffix(".md").write_text(markdown(llm.name, summary, results), encoding="utf-8")
    print(f"\n{summary['passed']}/{summary['total']} passed ({summary['pass_rate']:.0%}) · {summary['by_category']}")
    print(f"Report: {out.with_suffix('.md')}")


if __name__ == "__main__":
    asyncio.run(main())
