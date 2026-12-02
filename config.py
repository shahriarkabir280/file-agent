"""Provider settings. Every provider here speaks the OpenAI-compatible chat API,
so switching is just a different base_url / key / model.

Configure with environment variables or a .env file in this folder:
    AGENT_PROVIDER=ollama | groq | gemini | openrouter   (default: ollama)
    AGENT_MODEL=<model name>                             (required for cloud providers)
    AGENT_WORKSPACE=<folder the agent may touch>         (default: ./workspace)
    AGENT_CONTEXT_TOKENS=<model context window>          (default: 8192 for ollama, 32768 for cloud)
    GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY   (for that provider)
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

AGENT_DIR = Path(__file__).resolve().parent
load_dotenv(AGENT_DIR / ".env")

PROVIDERS = {
    "ollama": {"base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
               "key_env": None, "default_model": "file-agent-llama3.1", "context_tokens": 8192},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY", "default_model": None},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "default_model": None},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY", "default_model": None},
}


@dataclass
class Settings:
    provider: str
    base_url: str
    api_key: str
    model: str
    workspace: Path
    context_tokens: int = 8192


def load_settings(provider: str | None = None, model: str | None = None, workspace: str | None = None) -> Settings:
    provider = (provider or os.getenv("AGENT_PROVIDER", "ollama")).lower()
    if provider not in PROVIDERS:
        raise SystemExit(f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDERS)}")
    p = PROVIDERS[provider]

    model = model or os.getenv("AGENT_MODEL") or p["default_model"]
    if not model:
        raise SystemExit(f"Set AGENT_MODEL (or --model) to a model name from {provider}'s model list.")

    if p["key_env"]:
        api_key = os.getenv(p["key_env"])
        if not api_key:
            raise SystemExit(f"Set {p['key_env']} in your environment or .env file to use {provider}.")
    else:
        api_key = "ollama"  # Ollama ignores the key, but the client requires one

    ws = Path(workspace or os.getenv("AGENT_WORKSPACE") or AGENT_DIR / "workspace").expanduser()
    if not ws.is_absolute():
        ws = AGENT_DIR / ws
    context_tokens = int(os.getenv("AGENT_CONTEXT_TOKENS") or p.get("context_tokens", 32768))
    return Settings(provider, p["base_url"], api_key, model, ws.resolve(), context_tokens)
