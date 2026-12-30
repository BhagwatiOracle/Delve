import json
import os
from pathlib import Path

HOME = Path.home() / ".delve"
PROVIDERS = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "ollama": "http://localhost:11434/v1",
    "custom": "",
}


def load() -> dict:
    path = HOME / "config.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if os.getenv("MODEL"):  # the variables from earlier steps still work
        return {"provider": "env", "model": os.environ["MODEL"], "base_url": os.getenv("BASE_URL")}
    return {}


def save(config: dict) -> None:
    HOME.mkdir(exist_ok=True)
    (HOME / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def account(config: dict) -> str:
    # A custom key is tied to its URL, so it is never sent to another server.
    return config["base_url"] if config["provider"] == "custom" else config["provider"]


def get_key(config: dict) -> str | None:
    if config["provider"] == "env":
        return os.getenv("API_KEY")
    if config["provider"] == "ollama":
        return "ollama"  # local, no key needed
    try:
        import keyring
        return keyring.get_password("delve", account(config))
    except Exception:
        return None


def set_key(config: dict, key: str) -> bool:
    try:
        import keyring
        keyring.set_password("delve", account(config), key)
        return True
    except Exception:
        return False
