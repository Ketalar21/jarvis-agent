# Jarvis

A personal agentic assistant with a **hand-written agent loop** (no agent framework):
the model plans, calls tools, reads the results, and repeats until the task is done.
Every step is streamed as an event, so the CLI and the web UI can show what the agent is doing live.

## Status
| Stage | What | State |
|---|---|---|
| 0 | Repo, config, FastAPI, docker-compose | done (Docker not installed yet) |
| 1 | Agent loop + 3 tools (web_search, fetch_url, python_exec) | **done, 7 tests passing** |
| 2 | Web UI with live steps, LaTeX | done |
| 3 | Long-term memory (SQLite + local embeddings; Postgres + pgvector later) | **done, 17 tests passing** |
| 4 | MCP tool servers, Playwright browser, Docker sandbox | |
| 5 | Deep Research (parallel sub-agents, citations) | |
| 6 | Pulse (daily brief) | |
| 7 | Permissions, approvals, audit log | partly (DANGEROUS tools need approval) |
| 8 | Eval suite (25 tasks, graders, reports, model compare) | **done**: qwen2.5:7b = 56% |

## Architecture
```
jarvis/
  agent.py              the loop: LLM -> tool calls (parallel) -> results -> LLM ... -> final
  llm/base.py           provider-neutral types (LLMResponse, ToolCall)
  llm/anthropic_provider.py   Claude (Messages API, adaptive thinking, refusal fallback)
  llm/ollama_provider.py      local models on your GPU
  llm/fake.py           scripted model for tests
  tools/base.py         Tool = schema + timeout + permission level; input validation
  tools/builtin.py      web_search, fetch_url, python_exec
  tools/memory_tools.py remember, recall, forget
  memory.py             SQLite: memories (+ nomic-embed-text vectors, keyword fallback) and saved conversations
  server.py             FastAPI: POST /chat streams events (SSE)
  cli.py                terminal client
```

Design rules: tool failures go back to the model as errors (they never crash the loop);
independent tool calls run in parallel and return in one message; DANGEROUS tools need human approval;
the agent stops after `JARVIS_MAX_STEPS`.

## Run (Windows, no Docker needed)
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
copy .env.example .env        # then put your key / pick the provider
.venv/Scripts/python -m pytest
.venv/Scripts/jarvis "What's the weather in Bucharest today? Use the web."
.venv/Scripts/jarvis          # chat mode
.venv/Scripts/uvicorn jarvis.server:app --port 8000
```

## Security notes
- `python_exec` runs in a separate process inside `./workspace`, **not a real sandbox yet** (stage 4 moves it to a throwaway container).
- Secrets live in `.env`, which is git-ignored.
- The API binds to 127.0.0.1; reach it from other devices through Tailscale, not by opening ports.

## Evals
```bash
.venv/Scripts/python -m evals.run                                  # model from .env
.venv/Scripts/python -m evals.run --provider ollama --model qwen2.5:14b --repeat 3
.venv/Scripts/python -m evals.run --compare evals/results/A.json evals/results/B.json
```
25 tasks in 6 categories (math, info theory, electronics, web, memory, discipline), every expected value
computed independently. Graders are deterministic (numbers in any format, text, tools used, memory saved, language).
Reports go to `evals/results/` (JSON + Markdown).
