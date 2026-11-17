import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: os.getenv("JARVIS_PROVIDER", "anthropic"))
    anthropic_model: str = field(default_factory=lambda: os.getenv("JARVIS_ANTHROPIC_MODEL", "claude-opus-5-5"))
    effort: str = field(default_factory=lambda: os.getenv("JARVIS_EFFORT", "medium"))
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("JARVIS_OLLAMA_MODEL", "qwen2.5:7b"))
    ollama_ctx: int = field(default_factory=lambda: int(os.getenv("JARVIS_OLLAMA_CTX", "16384")))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("JARVIS_DB", "./data/jarvis.db")).resolve())
    embed_model: str = field(default_factory=lambda: os.getenv("JARVIS_EMBED_MODEL", "nomic-embed-text"))
    max_steps: int = field(default_factory=lambda: int(os.getenv("JARVIS_MAX_STEPS", "15")))
    workspace: Path = field(default_factory=lambda: Path(os.getenv("JARVIS_WORKSPACE", "./workspace")).resolve())


settings = Settings()
