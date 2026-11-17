"""First three tools: web search, fetch a page, run Python in the workspace."""
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from .base import Permission, Tool

UA = {"User-Agent": "Mozilla/5.0 (compatible; JarvisAgent/0.1)"}


def web_search(query: str, max_results: int = 5) -> str:
    """DuckDuckGo HTML endpoint: no API key needed. Swap for a real search API later."""
    r = httpx.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=UA, timeout=15, follow_redirects=True)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    out = []
    for res in soup.select(".result")[:max_results]:
        a = res.select_one(".result__a")
        snip = res.select_one(".result__snippet")
        if a:
            out.append(f"- {a.get_text(strip=True)}\n  {a.get('href')}\n  {snip.get_text(strip=True) if snip else ''}")
    return "\n".join(out) or "No results."


def fetch_url(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        raise ValueError("only http(s) URLs are allowed")
    r = httpx.get(url, headers=UA, timeout=20, follow_redirects=True)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else url
    text = " ".join(soup.get_text(" ").split())
    return f"# {title}\n{text}"


def make_python_exec(workspace: Path, timeout_s: int = 20):
    """Runs code in a separate process inside the workspace folder.
    NOT a real sandbox yet: in stage 4 this moves into a throwaway Docker container."""
    workspace.mkdir(parents=True, exist_ok=True)

    def python_exec(code: str) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".py", dir=workspace, delete=False, encoding="utf-8") as f:
            f.write(code)
            path = f.name
        try:
            p = subprocess.run(
                [sys.executable, "-I", path], cwd=workspace, capture_output=True, text=True, timeout=timeout_s
            )
        except subprocess.TimeoutExpired:
            return f"Timed out after {timeout_s}s"
        finally:
            Path(path).unlink(missing_ok=True)
        return f"exit={p.returncode}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}".strip()

    return python_exec


def default_tools(workspace: Path) -> list[Tool]:
    return [
        Tool(
            name="web_search",
            description="Search the web. Returns titles, URLs and snippets. Use fetch_url to read a result.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "1-10, default 5"},
                },
                "required": ["query"],
            },
            fn=web_search,
        ),
        Tool(
            name="fetch_url",
            description="Download a web page and return its readable text.",
            input_schema={
                "type": "object",
                "properties": {"url": {"type": "string", "description": "http(s) URL"}},
                "required": ["url"],
            },
            fn=fetch_url,
        ),
        Tool(
            name="python_exec",
            description=(
                "Run a Python script and get stdout/stderr. Use for math, data processing, "
                "or files in the workspace folder (the current directory). Print what you need to see."
            ),
            input_schema={
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Full Python source"}},
                "required": ["code"],
            },
            fn=make_python_exec(workspace),
            permission=Permission.WRITE,
            timeout_s=30,
        ),
    ]
