import asyncio
import difflib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

from . import sandbox as shells
from .safety import MARK, Policy, is_secret, redact

MAX_OUTPUT = 5000
SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]  # name -> description; strings unless listed in `integers`
    run: Callable[..., Awaitable[str]]
    mutating: bool = False
    optional: tuple[str, ...] = ()
    integers: tuple[str, ...] = ()
    preview: Callable[..., str] | None = None  # what the user sees before approving

    raw_schema: dict | None = None  # MCP tools bring their own, and check arguments themselves

    def schema(self) -> dict:
        if self.raw_schema is not None:
            return {"type": "function", "function": {
                "name": self.name, "description": self.description, "parameters": self.raw_schema}}
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object",
                           "properties": {k: {"type": "integer" if k in self.integers else "string", "description": v}
                                          for k, v in self.params.items()},
                           "required": [k for k in self.params if k not in self.optional], "additionalProperties": False}}}


class Registry:
    def __init__(self, tools: list[Tool], approve: Callable[[str, str], Awaitable[bool | str]],
                 policy: Policy | None = None):
        self.policy = policy or Policy()
        self.tools = {t.name: t for t in tools}
        self.approve = approve

    def schemas(self):
        return [t.schema() for t in self.tools.values()]

    async def invoke(self, name: str, raw: str) -> str:
        """Never raises for bad input: errors go back to the model so it can recover."""
        tool = self.tools.get(name)
        if not tool:
            return f"ERROR: unknown tool {name!r}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as e:
            return f"ERROR: arguments are not valid JSON: {e}"
        if not isinstance(args, dict):
            return "ERROR: arguments must be a JSON object"
        external = tool.raw_schema is not None
        if not external and (unknown := set(args) - set(tool.params)):
            return f"ERROR: unknown arguments {sorted(unknown)}"
        if not external and (missing := set(tool.params) - set(tool.optional) - set(args)):
            return f"ERROR: missing arguments {sorted(missing)}"
        for key, value in ({} if external else args).items():
            if key in tool.integers:
                if type(value) is not int or value < 1:
                    return f"ERROR: {key} must be a positive integer"
            elif not isinstance(value, str):
                return f"ERROR: {key} must be a string"
        if any(MARK in str(args.get(k, "")) for k in ("content", "new")):
            return f"ERROR: {MARK} stands for a hidden secret; do not write it into files"
        decision = self.policy.decide(name, args, tool.mutating)
        if decision == "deny":
            return "ERROR: blocked by policy"
        if decision == "ask":
            try:
                shown = tool.preview(**args) if tool.preview else repr(args)
            except Exception as e:  # e.g. an edit that cannot apply: don't ask the user
                return redact(f"ERROR: {type(e).__name__}: {e}")
            answer = await self.approve(name, shown)
            if not answer:
                return "ERROR: the user denied this action"
            if answer == "always":
                self.policy.remember(name, args)
        try:
            out = redact(await tool.run(**args))  # before truncating, so no secret is split
        except Exception as e:
            return redact(f"ERROR: {type(e).__name__}: {e}")
        return out if len(out) <= MAX_OUTPUT else out[:MAX_OUTPUT] + "\n[truncated]"


def builtin_tools(root: Path, timeout: float = 60, sandbox: bool = False,
                  image: str = "python:3.12-slim", on_write: Callable[[str, bytes | None, bytes], None] | None = None) -> list[Tool]:
    root = root.resolve()

    def safe(path: str) -> Path:
        p = (root / path).resolve()
        if not p.is_relative_to(root):
            raise PermissionError("path is outside the workspace")
        if is_secret(path) or is_secret(p.relative_to(root)):
            raise PermissionError("secret files are off limits")
        return p

    def writable(path: str) -> Path:
        p = safe(path)
        if ".git" in (part.lower() for part in p.relative_to(root).parts):
            raise PermissionError(".git is read-only")
        return p

    def load(path: str) -> str:
        with open(safe(path), encoding="utf-8", newline="") as f:  # keep CRLF as is
            return f.read()

    def save(path: str, content: str) -> None:
        """Write to a temp file, then rename, so a crash can't leave half a file."""
        p = writable(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        mask = os.umask(0)
        os.umask(mask)
        mode = p.stat().st_mode if p.exists() else 0o666 & ~mask
        fd, tmp = tempfile.mkstemp(dir=p.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(content)
            os.chmod(tmp, mode)
            if on_write:  # checkpoint before the file changes
                before = p.read_bytes() if p.exists() else None
                on_write(p.relative_to(root).as_posix(), before, content.encode("utf-8"))
            os.replace(tmp, p)
        finally:
            Path(tmp).unlink(missing_ok=True)
            

    def diff(path: str, before: str, after: str) -> str:
        lines = difflib.unified_diff(before.splitlines(), after.splitlines(), path, path, lineterm="")
        return "\n".join(lines) or f"(no line changes in {path})"

    def replaced(path: str, old: str, new: str) -> tuple[str, str]:
        before = load(path)
        if "\r\n" in before:  # models usually send plain newlines
            old, new = (x.replace("\r\n", "\n").replace("\n", "\r\n") for x in (old, new))
        count = before.count(old) if old else 0
        if count != 1:
            raise ValueError(f"old text must match exactly once, found {count}. "
                             "Read the file again and include more surrounding lines.")
        return before, before.replace(old, new, 1)

    async def read_file(path, offset=1, limit=500):
        lines = load(path).splitlines()
        part = lines[offset - 1:offset - 1 + limit]
        body = "\n".join(f"{n}|{line}" for n, line in enumerate(part, offset))
        end = offset + len(part) - 1
        more = f"\n[{len(lines) - end} more lines; continue with offset={end + 1}]" if end < len(lines) else ""
        return body + more

    async def write_file(path, content):
        save(path, content)
        return f"wrote {len(content)} characters to {path}"

    def preview_write(path, content):
        writable(path)
        return diff(path, load(path) if safe(path).exists() else "", content)

    async def edit_file(path, old, new):
        save(path, replaced(path, old, new)[1])  # re-checked: the file may have changed
        return f"edited {path}"

    def preview_edit(path, old, new):
        writable(path)
        return diff(path, *replaced(path, old, new))

    def files(pattern: str):
        for p in sorted(root.glob(pattern)):
            rel = p.relative_to(root)
            if not p.is_file() or SKIP & set(rel.parts) or not p.resolve().is_relative_to(root):
                continue
            if not (is_secret(rel) or is_secret(p.resolve().relative_to(root))):
                yield rel.as_posix(), p

    def search(regex: re.Pattern, pattern: str) -> str:
        hits = []
        for name, p in files(pattern):
            try:
                if p.stat().st_size > 1_000_000:
                    continue
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{name}:{n}: {line.strip()[:200]}")
                    if len(hits) == 100:
                        return "\n".join(hits + ["[more matches; narrow the search]"])
        return "\n".join(hits) or "no matches"

    async def grep(regex, files="**/*"):
        return await asyncio.to_thread(search, re.compile(regex), files)

    async def glob(pattern):
        names = await asyncio.to_thread(lambda: [name for name, _ in files(pattern)])
        more = [f"[{len(names) - 200} more files]"] if len(names) > 200 else []
        return "\n".join(names[:200] + more) or "no files"

    async def shell(command):
        return await shells.run(root, command, timeout, sandbox, image)

    return [
        Tool("read_file", "Read a text file. Lines are prefixed 'number|'; the prefix is not in the file.",
             {"path": "relative path", "offset": "first line, from 1", "limit": "number of lines"},
             read_file, optional=("offset", "limit"), integers=("offset", "limit")),
        Tool("glob", "Find files by name.", {"pattern": "e.g. **/*.py"}, glob),
        Tool("grep", "Search file contents.",
             {"regex": "Python regular expression", "files": "glob to limit the search"},
             grep, optional=("files",)),
        Tool("edit_file", "Replace one exact, unique piece of text in a file.",
             {"path": "relative path", "old": "text to replace, copied exactly", "new": "replacement"},
             edit_file, mutating=True, preview=preview_edit),
        Tool("write_file", "Create a new file. Use edit_file to change an existing one.",
             {"path": "relative path", "content": "full file content"},
             write_file, mutating=True, preview=preview_write),
        Tool("shell", "Run a shell command in the workspace.", {"command": "the command"}, shell, mutating=True),
    ]
