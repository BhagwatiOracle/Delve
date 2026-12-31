import asyncio
import json
import os
import re
import signal
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from urllib.parse import urlparse

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.formatted_text import FormattedText

from . import __version__, settings
from .agent import Agent
from .context import estimate
from .extensions import find_skills, skill_tool, task_tool
from .mcp_client import connect
from .provider import OpenAICompatible, ProviderError, Resilient
from .safety import Policy, register_secret
from .session import Session
from .tools import Registry, builtin_tools
from .ui import UI, clean, console

HELP = """/api      choose provider and enter API key
/model    pick a model (/model mini filters the list)
/tools    list tools
/skills   list skills
/mcp      list configured MCP servers and their tools
/fallbacks  list backup models (/fallbacks add|remove NAME, /fallbacks clear)
/context  show context usage
/undo     revert the last file edits
/clear    start a new session
/exit     quit      (Ctrl+C stops the current turn)"""


# Next to the harness code, not in whatever folder you are working on.
PROJECT_MCP = Path(__file__).resolve().parent.parent / "mcp_servers" / "harness.json"


def project_servers(path: Path = PROJECT_MCP) -> dict:
    """Only servers are read from here: permission rules stay in your home folder."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")).get("mcp_servers", {})
    except (ValueError, OSError) as e:
        say(f"Could not read {path}: {e}", "red")
        return {}


def say(text: str, style: str = "") -> None:
    console.print(clean(text), style=style, markup=False)


class App:
    def __init__(self):
        self.ui, self.config, self.agent = UI(), settings.load(), None
        self.input = PromptSession(completer=WordCompleter(HELP_WORDS, sentence=True))

    async def ask(self, prompt: str, secret: bool = False) -> str:
        # A separate session, so answers and keys never enter the input history.
        return (await PromptSession().prompt_async(prompt, is_password=secret,
                                                   handle_sigint=False)).strip()

    async def approve(self, name, preview):
        self.ui.end()
        self.ui.approval(name, preview)
        always = ", a = always this session" if name == "shell" else ""
        try:
            answer = (await self.ask(f"Allow? [y/N{always}] ")).lower()
        except (KeyboardInterrupt, EOFError):
            raise asyncio.CancelledError
        return "always" if always and answer == "a" else answer == "y"

    def connect_model(self) -> bool:
        key = settings.get_key(self.config) if self.config.get("model") else None
        if not key:
            return False
        register_secret(key)
        names = [self.config["model"], *self.fallbacks()]
        self.agent.provider = Resilient(
            [OpenAICompatible(m, key, self.config.get("base_url")) for m in names if m],
            notify=lambda t: say(t, "yellow"))
        return True

    def fallbacks(self) -> list[str]:
        """Saved backups plus FALLBACK_MODEL, in the order they are tried."""
        names = [*self.config.get("fallbacks", []), os.getenv("FALLBACK_MODEL")]
        return [n for n in dict.fromkeys(names) if n and n != self.config.get("model")]

    def manage_fallbacks(self, text: str) -> None:
        if not self.config:
            return say("Run /api first.", "yellow")
        action, _, name = text.strip().partition(" ")
        name = name.strip()
        saved = list(self.config.get("fallbacks", []))
        if action == "add" and name and name not in saved:
            saved.append(name)
        elif action == "remove" and name in saved:
            saved.remove(name)
        elif action == "clear" and not name:
            saved = []
        elif action:
            return say("Nothing changed. Use: /fallbacks add|remove NAME, or /fallbacks clear", "yellow")
        if action:
            self.config = {**self.config, "fallbacks": saved}
            if self.config["provider"] != "env":
                settings.save(self.config)
            self.connect_model()
        names = self.fallbacks()
        if not names:
            return say("No fallback models. Add one with /fallbacks add NAME", "yellow")
        for number, model in enumerate(names, 1):
            say(f"  {number}. {model}")

    async def setup_api(self) -> None:
        names = list(settings.PROVIDERS)
        for number, name in enumerate(names, 1):
            say(f"  {number}. {name}")
        choice = await self.ask("Provider number: ")
        if not (choice.isdigit() and 0 < int(choice) <= len(names)):
            return say("cancelled", "yellow")
        provider = names[int(choice) - 1]
        url = settings.PROVIDERS[provider] or await self.ask("Base URL: ")
        parsed = urlparse(url)
        if not (parsed.scheme == "https" or
                (parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1"))):
            return say("Use https:// (http only for localhost).", "red")
        config = {"provider": provider, "base_url": url}
        if provider == "ollama":
            key = "ollama"
        else:
            key = await self.ask("API key (hidden, Enter keeps the saved one): ", secret=True)
            if key and not settings.set_key(config, key):
                return say("No OS credential store. Set API_KEY, MODEL and BASE_URL instead.", "red")
            key = key or settings.get_key(config)
        if not key:
            return say("No key saved.", "red")
        register_secret(key)
        await self.pick_model(config=config, key=key)

    async def pick_model(self, text: str = "", config: dict | None = None, key: str | None = None) -> None:
        config = dict(config or self.config)
        if not config:
            return say("Run /api first.", "yellow")
        key = key or settings.get_key(config)
        if not key:
            return say("No API key. Run /api.", "yellow")
        try:
            from openai import AsyncOpenAI
            async with AsyncOpenAI(api_key=key, base_url=config.get("base_url"),
                                   timeout=20, max_retries=0) as client:
                found = sorted([m.id async for m in await client.models.list()])
        except Exception as e:
            say(f"Could not list models: {e}", "yellow")
            found = []
        shown = [m for m in found if text.lower() in m.lower()][:40]
        for number, name in enumerate(shown, 1):
            say(f"  {number:>2}. {name}")
        if len(found) > len(shown):
            say(f"  showing {len(shown)} of {len(found)}; type part of a name after /model", "dim")
        choice = await self.ask("Model number or full name: ")
        if choice.isdigit():
            choice = shown[int(choice) - 1] if 0 < int(choice) <= len(shown) else ""
        if not choice:
            return say("cancelled", "yellow")
        self.config = {**config, "model": choice}
        if config["provider"] != "env":
            settings.save(self.config)
        self.connect_model()
        say(f"Using {choice}", "green")

    def show_tools(self) -> None:
        # Skill loaders and MCP tools have their own commands.
        say("\n".join(name for name, tool in self.agent.registry.tools.items()
                      if tool.raw_schema is None and name not in ("load_skill", "load_project_skill")))

    def show_skills(self) -> None:
        folders = (("personal", settings.HOME / "skills"), ("project", Path.cwd() / "skills"))
        found = False
        for label, folder in folders:
            for name, (description, _) in find_skills(folder).items():
                say(f"{name}  ({label})  {description}")
                found = True
        if not found:
            say("No skills. Add <name>/SKILL.md in " + " or ".join(str(f) for _, f in folders), "yellow")

    def show_mcp(self) -> None:
        if not self.mcp_servers:
            return say(f"No MCP servers in {self.config_file}", "yellow")
        for server, config in self.mcp_servers.items():
            prefix = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}__")
            names = [n[len(prefix):] for n, t in self.agent.registry.tools.items()
                     if t.raw_schema is not None and n.startswith(prefix)]
            # Never print args, env or headers: they can hold tokens.
            target = config["url"].split("?")[0] if "url" in config else config.get("command", "?")
            kind = "remote" if "url" in config else "local"
            status = f"{len(names)} tools" if names else "no tools loaded"
            say(f"{server}  ({kind}: {target})  {status}", "green" if names else "yellow")
            for name in names:
                say(f"    {name}")

    async def turn(self, prompt: str) -> None:
        self.session.turn += 1
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(self.agent.run(prompt))
        if os.name == "nt":  # Ctrl+C stops this turn only
            signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(task.cancel))
        else:
            loop.add_signal_handler(signal.SIGINT, task.cancel)
        try:
            with_status = await task
            if with_status.startswith("Stopped after"):
                say(with_status, "yellow")
        except asyncio.CancelledError:
            say("\n[cancelled]", "yellow")
        except ProviderError as e:
            say(f"\nModel error: {e}", "red")
        finally:
            self.ui.end()
            if os.name == "nt":
                signal.signal(signal.SIGINT, signal.default_int_handler)
            else:
                loop.remove_signal_handler(signal.SIGINT)

    async def run(self, stack) -> None:
        root, store = Path.cwd(), settings.HOME / "sessions"
        store.mkdir(parents=True, exist_ok=True)
        self.session = (Session.resume if "--resume" in sys.argv else Session)(root, store)
        sandbox = os.getenv("SANDBOX") == "docker"
        tools = builtin_tools(root, sandbox=sandbox,
                              image=os.getenv("SANDBOX_IMAGE", "python:3.12-slim"),
                              on_write=lambda *a: self.session.checkpoint(*a))
        rules = Path.home() / ".delve.json"
        if not rules.exists():
            rules = Path.home() / ".myharness.json"
        policy = Policy.load(rules)
        policy.mcp_servers = {**policy.mcp_servers, **project_servers()}
        self.mcp_servers, self.config_file = policy.mcp_servers, f"{PROJECT_MCP} or {rules}"
        tools += await connect(stack, policy.mcp_servers,
                       lambda m: say(m, "yellow") if "failed" in m else None)
        tools += skill_tool("load_skill", settings.HOME / "skills", trusted=True)
        tools += skill_tool("load_project_skill", root / "skills", trusted=False)
        tools.append(task_tool(lambda: self.agent, self.ui.tool_start))
        self.agent = Agent(None, Registry(tools, self.approve, policy), on_text=self.ui.stream,
                           context_limit=int(os.getenv("CONTEXT_LIMIT", "64000")),
                           on_change=lambda m: self.session.save(m),
                           on_tool=self.ui.tool_start, on_result=self.ui.tool_end)
        if self.session.messages:
            self.agent.messages[1:] = self.session.messages[1:]
        self.session.messages = self.agent.messages
        ready = self.connect_model()
        self.ui.banner(__version__, {
            "model": self.config.get("model", "not set"),
            "cwd": str(root),
            "shell": "Docker sandbox" if sandbox else "HOST (no sandbox)",
            "approval": "on-request",
            "commands": " ".join(HELP_WORDS)})
        if not ready:
            say("No model configured. Run /api to get started.", "yellow")
        while True:
            try:
                prompt = (await self.input.prompt_async(FormattedText([("", "\n"), ("bold #3b78ff", "\u276f ")]))).strip()
                command, _, rest = prompt.partition(" ")
                if command in ("/exit", "exit", "quit"):
                    return
                elif command == "/help":
                    say(HELP)
                elif command == "/api":
                    await self.setup_api()
                elif command == "/model":
                    await self.pick_model(rest.strip())
                elif command == "/tools":
                    self.show_tools()
                elif command == "/skills":
                    self.show_skills()
                elif command == "/mcp":
                    self.show_mcp()
                elif command == "/fallbacks":
                    self.manage_fallbacks(rest)
                elif command == "/context":
                    used = estimate(self.agent.messages, self.agent.registry.schemas())
                    say(f"about {used} of {self.agent.context_limit} tokens")
                elif command == "/undo":
                    names = self.session.undo()
                    say(f"restored: {', '.join(names)}" if names else "nothing to undo")
                elif command == "/clear":
                    del self.agent.messages[1:]
                    self.session = Session(root, store)
                    self.session.messages = self.agent.messages
                    say("new session", "green")
                elif command.startswith("/"):
                    say("Unknown command. Try /help.", "yellow")
                elif prompt:
                    if self.agent.provider:
                        await self.turn(prompt)
                    else:
                        say("Run /api first.", "yellow")
            except KeyboardInterrupt:
                say("(type /exit to quit)", "dim")
            except EOFError:
                return
            except (ValueError, OSError) as e:
                say(f"Error: {e}", "red")


HELP_WORDS = [line.split()[0] for line in HELP.splitlines()]


async def main():
    async with AsyncExitStack() as stack:
        await App().run(stack)


def run():
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
