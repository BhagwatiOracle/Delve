from pathlib import Path
from typing import Callable

from .agent import Agent
from .tools import Registry, Tool

READ_ONLY = ("read_file", "glob", "grep")


def find_skills(folder: Path) -> dict[str, tuple[str, Path]]:
    """name -> (description, path) for every <folder>/<name>/SKILL.md."""
    skills = {}
    for path in sorted(folder.glob("*/SKILL.md")):
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        description = next((line.split(":", 1)[1].strip() for line in lines[:10]
                            if line.startswith("description:")), "")
        skills[path.parent.name] = (description[:300], path)
    return skills


def skill_tool(tool_name: str, folder: Path, trusted: bool) -> list[Tool]:
    skills = find_skills(folder)
    if not skills:
        return []

    def body(name: str) -> str:
        if name not in skills:
            raise ValueError(f"unknown skill; choose from {list(skills)}")
        path = skills[name][1]
        if not path.resolve().is_relative_to(folder.resolve()):
            raise PermissionError("skill points outside the skills folder")
        return path.read_text(encoding="utf-8-sig")

    async def load(name):
        return body(name)

    listing = "\n".join(f"- {name}: {description}" for name, (description, _) in skills.items())
    # Project skills may come from someone else's repository, so you approve them first.
    return [Tool(tool_name, f"Load instructions for a task before starting it. Skills:\n{listing}",
                 {"name": "skill name"}, load, mutating=not trusted, preview=body)]


def task_tool(parent: Callable[[], Agent], on_tool: Callable[[str, str], None]) -> Tool:
    async def task(prompt):
        main = parent()
        # Read-only tools only, and no 'task' tool, so a subagent cannot spawn more.
        tools = [t for name, t in main.registry.tools.items() if name in (*READ_ONLY, "load_skill")]

        async def refuse(*_):
            return False

        helper = Agent(main.provider, Registry(tools, refuse, main.registry.policy), max_turns=15,
                       context_limit=main.context_limit,
                       on_tool=lambda name, args: on_tool(f"subagent: {name}", args))
        return await helper.run(prompt)  # a fresh history: only the answer comes back

    return Tool("task", "Give a research job (searching or reading many files) to a read-only subagent. "
                        "It sees nothing of this conversation, so include all details.",
                {"prompt": "the full job and what to report back"}, task)
