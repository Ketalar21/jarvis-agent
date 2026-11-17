from ..config import Settings
from .base import LLM, LLMResponse, ToolCall


def make_llm(s: Settings) -> LLM:
    if s.provider == "anthropic":
        from .anthropic_provider import AnthropicLLM
        return AnthropicLLM(model=s.anthropic_model, effort=s.effort)
    if s.provider == "ollama":
        from .ollama_provider import OllamaLLM
        return OllamaLLM(model=s.ollama_model, url=s.ollama_url, num_ctx=s.ollama_ctx)
    raise ValueError(f"unknown provider {s.provider!r} (use 'anthropic' or 'ollama')")


__all__ = ["LLM", "LLMResponse", "ToolCall", "make_llm"]
