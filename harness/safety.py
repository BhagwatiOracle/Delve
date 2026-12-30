import json
import os
import re
from fnmatch import fnmatch
from pathlib import Path, PurePath

SECRET_FILES = (".env", ".env.*", ".envrc", "*.pem", "*.key", "*.p12", "id_rsa*", "id_ed25519*",
                ".npmrc", ".netrc", ".pypirc", "credentials", "credentials.json")
SECRET_DIRS = {".ssh", ".aws", ".gnupg"}
TEMPLATES = (".env.example", ".env.sample")
MARK = "[REDACTED]"

# A safety net against obvious mistakes, NOT a security boundary: easy to get around.
DENY = [r"\bsudo\b", r"\brm\s+-\w*[rf]\w*\s+(/|~|\$HOME)(\s|\*|$)", r"\bgit\s+push\b.*(--force\b|\s-f\b)",
        r"\b(curl|wget)\b.*\|\s*(ba|z)?sh\b", r"\bmkfs\b"]

#regular expression searches for recognizable secret formats
TOKENS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bAKIA[0-9A-Z]{16}\b"
    r"|\bAIza[0-9A-Za-z_-]{35}|\bxox[abprs]-[A-Za-z0-9-]{10,}", re.S)
#detect passwords assigned to variables
ASSIGNED = re.compile(r"(\b[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)\s*=\s*[\"']?)([A-Za-z0-9_\-+/=.]{16,})(?![\w(\[])")
#identify sensitive environment variable names
SECRET_ENV = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def is_secret(path: str | PurePath) -> bool:
    '''checks whether a given file path points to a sensitive file'''
    parts = [p.lower() for p in PurePath(path).parts]
    if not parts or parts[-1] in TEMPLATES:
        return False
    return bool(SECRET_DIRS & set(parts)) or any(fnmatch(parts[-1], p) for p in SECRET_FILES)

KNOWN: set[str] = set()

def register_secret(value: str) -> None:
    if len(value) >= 8:
        KNOWN.add(value)

def redact(text: str) -> str:
    for name, value in os.environ.items():
        if name.endswith(SECRET_ENV) and len(value) >= 8:
            text = text.replace(value, MARK)
    return ASSIGNED.sub(lambda m: m[1] + MARK, TOKENS.sub(MARK, text))


class Policy:
    def __init__(self, allow_commands=(), deny_commands=(), mcp_servers=None):
        self.mcp_servers = mcp_servers or {}
        self.allowed = set(allow_commands)  # exact commands only; prefixes can be chained with ';'
        self.deny = [re.compile(p) for p in (*DENY, *deny_commands)]

    @classmethod
    def load(cls, path: Path):
        """Keep this file outside the workspace, so the model can't grant itself access."""
        data = json.loads(path.read_text()) if path.exists() else {}
        return cls(data.get("allow_commands", []), data.get("deny_commands", []), data.get("mcp_servers"))

    def decide(self, name: str, args: dict, mutating: bool) -> str:
        command = args.get("command", "") if name == "shell" else ""
        if command and any(p.search(command) for p in self.deny):
            return "deny"
        if not mutating or command in self.allowed:
            return "allow"
        return "ask"

    def remember(self, name: str, args: dict) -> None:
        if name == "shell":
            self.allowed.add(args["command"])
