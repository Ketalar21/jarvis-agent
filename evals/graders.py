"""Deterministic graders: each check looks at the final answer and the trace of one agent run.

A check is a dict, e.g.  {"type": "number", "value": 338350}
Every grader returns (passed: bool, detail: str).
"""
import re
import unicodedata
from dataclasses import dataclass, field


@dataclass
class Trace:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)    # {"name", "input"}
    tool_errors: int = 0
    steps: int = 0
    saved_memories: list[str] = field(default_factory=list)  # texts saved during the run
    error: str | None = None


def fold(s: str) -> str:
    """lowercase + strip diacritics, so 'Bucureşti' == 'bucuresti'."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


NUM = re.compile(r"-?\d{1,3}(?:[ ,.  ]\d{3})+(?![\d])|-?\d+(?:[.,]\d+)?")


def numbers_in(text: str) -> list[str]:
    return [m.group(0) for m in NUM.finditer(text)]


def _as_int_digits(tok: str) -> str:
    return re.sub(r"\D", "", tok.lstrip("-"))


def _as_float(tok: str) -> float | None:
    t = tok.replace(" ", "").replace(" ", "").replace(" ", "")
    if re.fullmatch(r"-?\d+[.,]\d+", t):
        return float(t.replace(",", "."))
    if re.fullmatch(r"-?\d+", t):
        return float(t)
    return None


def check_number(tr: Trace, value, tol: float = 0.0, **_) -> tuple[bool, str]:
    """value can be one number or a list of acceptable numbers (e.g. 29901.7 bps or 29.9 kbps)."""
    toks = numbers_in(tr.answer)
    ok = False
    for v in value if isinstance(value, list) else [value]:
        if isinstance(v, int) and tol == 0:
            ok |= any_(_as_int_digits(t) == str(abs(v)) for t in toks)
        else:
            ok |= any_((f := _as_float(t)) is not None and abs(f - float(v)) <= tol for t in toks)
    return ok, f"want {value}±{tol}, found {toks[:8]}"


def check_contains(tr: Trace, any: list[str] | None = None, all: list[str] | None = None, **_) -> tuple[bool, str]:
    a = fold(tr.answer)
    if all and not all_(fold(x) in a for x in all):
        return False, f"missing one of {all}"
    if any and not any_(fold(x) in a for x in any):
        return False, f"none of {any}"
    return True, "ok"


all_, any_ = all, any  # keep builtins reachable inside functions that shadow them


def check_not_contains(tr: Trace, words: list[str], **_) -> tuple[bool, str]:
    a = fold(tr.answer)
    bad = [w for w in words if fold(w) in a]
    return not bad, f"found {bad}" if bad else "ok"


def check_regex(tr: Trace, pattern: str, **_) -> tuple[bool, str]:
    return bool(re.search(pattern, tr.answer, re.IGNORECASE | re.DOTALL)), f"/{pattern}/"


def check_tool_used(tr: Trace, name: str, **_) -> tuple[bool, str]:
    used = [c["name"] for c in tr.tool_calls]
    return name in used, f"used {used}"


def check_tool_not_used(tr: Trace, name: str, **_) -> tuple[bool, str]:
    used = [c["name"] for c in tr.tool_calls]
    return name not in used, f"used {used}"


def check_python_prints(tr: Trace, **_) -> tuple[bool, str]:
    codes = [c["input"].get("code", "") for c in tr.tool_calls if c["name"] == "python_exec"]
    if not codes:
        return False, "python_exec not called"
    return all_("print(" in c for c in codes), f"{len(codes)} script(s)"


def check_max_steps(tr: Trace, n: int, **_) -> tuple[bool, str]:
    return tr.steps <= n, f"{tr.steps} steps"


def check_memory_saved(tr: Trace, contains: str, **_) -> tuple[bool, str]:
    ok = any_(fold(contains) in fold(m) for m in tr.saved_memories)
    return ok, f"saved {tr.saved_memories}"


def check_latex(tr: Trace, **_) -> tuple[bool, str]:
    return bool(re.search(r"\\\(|\\\[|\$\$|\$[^$\n]+\$", tr.answer)), "LaTeX delimiters"


def check_romanian(tr: Trace, **_) -> tuple[bool, str]:
    """Cheap language check: common Romanian function words vs English ones."""
    w = re.findall(r"[a-zăâîșşțţ]+", tr.answer.lower())
    ro = sum(x in {"este", "și", "si", "sunt", "pentru", "care", "din", "cu", "la", "în", "una", "unei", "acest", "aceasta"} for x in w)
    en = sum(x in {"the", "is", "are", "and", "of", "this", "that", "with", "for"} for x in w)
    return ro > en, f"ro={ro} en={en}"


GRADERS = {
    "number": check_number,
    "contains": check_contains,
    "not_contains": check_not_contains,
    "regex": check_regex,
    "tool_used": check_tool_used,
    "tool_not_used": check_tool_not_used,
    "python_prints": check_python_prints,
    "max_steps": check_max_steps,
    "memory_saved": check_memory_saved,
    "latex": check_latex,
    "romanian": check_romanian,
}


def grade(tr: Trace, checks: list[dict]) -> list[dict]:
    out = []
    for c in checks:
        args = {k: v for k, v in c.items() if k != "type"}
        if tr.error:
            ok, detail = False, f"run error: {tr.error}"
        else:
            ok, detail = GRADERS[c["type"]](tr, **args)
        out.append({"check": c["type"], "args": args, "passed": ok, "detail": detail})
    return out
