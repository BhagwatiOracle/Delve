import base64
import hashlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path


def digest(data: bytes | None) -> str | None:
    '''Converts data into a SHA-256 hash'''
    return None if data is None else hashlib.sha256(data).hexdigest()


def repair(messages: list[dict]) -> list[dict]:
    """A crash can leave tool calls without results, which the API rejects- it repairs the tool msg
    it inserts missing tool results if the agent crashed during a tool call
    """
    answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    fixed, pending = [], []
    for m in [*messages, None]:
        if m is None or m["role"] != "tool":
            fixed += [{"role": "tool", "tool_call_id": i,
                       "content": "ERROR: interrupted; check whether it ran"} for i in pending]
            pending = []
        if m is not None:
            fixed.append(m)
            pending += [c["id"] for c in m.get("tool_calls", []) if c["id"] not in answered]
    return fixed


class Session:
    def __init__(self, root: Path, base: Path, name: str | None = None):
        self.root = root.resolve()
        folder = base / hashlib.sha256(str(self.root).encode()).hexdigest()[:12]
        folder.mkdir(parents=True, exist_ok=True)
        name = name or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        self.path = folder / f"{name}.json"
        self.messages: list[dict] = [] #Conversation history
        self.changes: list[dict] = [] #File modification records used for undo
        self.turn = 0

    @classmethod
    def resume(cls, root: Path, base: Path):
        '''Recover a previous session'''
        session = cls(root, base)
        #sort all the session json file
        saved = sorted(session.path.parent.glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
        if saved:
            session.path = saved[-1] #selects the most recently modified session
            data = json.loads(session.path.read_text(encoding="utf-8"))
            session.messages = repair(data["messages"])
            session.changes, session.turn = data["changes"], data["turn"] #Restores the file modification history and turn number.
        return session

    def save(self, messages: list[dict] | None = None) -> None:
        '''Persisting the session'''
        if messages is not None:
            self.messages = messages
        data = {"messages": self.messages, "changes": self.changes, "turn": self.turn}
        #Atomic file replacement
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")  # private to this user
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)

    def checkpoint(self, path: str, before: bytes | None, after: bytes) -> None:
        """Recording file changes"""
        old = None if before is None else base64.b64encode(before).decode()
        self.changes.append({"turn": self.turn, "path": path, "before": old, "after": digest(after)})
        self.save()

    def undo(self) -> list[str]:
        """Revert the latest turn that edited files. All or nothing."""
        if not self.changes:
            return []
        turn = self.changes[-1]["turn"]
        first, last = {}, {}
        for c in self.changes:
            if c["turn"] == turn:
                first.setdefault(c["path"], c)
                last[c["path"]] = c
        plan = []
        for name, change in first.items():
            p = (self.root / name).resolve()
            if not p.is_relative_to(self.root):
                raise ValueError(f"{name} now points outside the workspace")
            before = None if change["before"] is None else base64.b64decode(change["before"])
            current = p.read_bytes() if p.exists() else None
            if current == before:
                continue
            if digest(current) != last[name]["after"]:
                raise ValueError(f"{name} changed after the agent edited it; not overwriting")
            plan.append((name, p, before))
        for name, p, before in plan:
            if before is None:
                p.unlink()
            else:
                p.write_bytes(before)
        self.changes = [c for c in self.changes if c["turn"] != turn]
        names = [name for name, _, _ in plan]
        if names:
            self.messages.append({"role": "user", "content": f"(I undid your changes to: {', '.join(names)})"})
        self.save()
        return names
