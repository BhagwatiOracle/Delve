import re

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text


LOGO = r"""
██████╗ ███████╗██╗    ██╗   ██╗███████╗
██╔══██╗██╔════╝██║    ██║   ██║██╔════╝
██║  ██║█████╗  ██║    ██║   ██║█████╗
██║  ██║██╔══╝  ██║    ╚██╗ ██╔╝██╔══╝
██████╔╝███████╗███████╗╚████╔╝ ███████╗
╚═════╝ ╚══════╝╚══════╝ ╚═══╝  ╚══════╝
"""
console = Console(highlight=False)


def logo() -> Text:
    lines = LOGO.strip("\n").splitlines()
    return Text("\n".join(line.ljust(49) for line in lines), style="bold cyan",
                no_wrap=True, overflow="crop")


def clean(text: str) -> str:
    """Strip terminal control codes: model or file text must not redraw your screen."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)


def panel(title: str, body, style: str = "cyan", subtitle: str = "") -> None:
    console.print(Panel(body, title=Text(title, style=f"bold {style}"), title_align="left",
                        subtitle=subtitle or None, subtitle_align="right",
                        border_style=style, box=box.ROUNDED, padding=(0, 2)))


class UI:
    def __init__(self):
        self.streaming = False

    def banner(self, version: str, rows: dict[str, str]) -> None:
        table = Table.grid(padding=(0, 3))
        table.add_column(style="grey50", no_wrap=True)
        table.add_column(overflow="fold")
        for label, value in rows.items():
            table.add_row(label, Text(clean(value), style="#b4009e" if label == "mode" else ""))
        body = Group(Text(), Align.center(logo()),
                     Text(f"    Delve v{version}", style="bold"), Text(), table, Text())
        console.print(Panel(body, border_style="#5fd7d7", box=box.ROUNDED, padding=(0, 2),
                            subtitle=Text(" type /help for commands ", style="grey50"),
                            subtitle_align="right"))
        console.print(Panel(Text("Delve ready — what are we building today?", style="#3a96dd"),
                            border_style="grey35", box=box.ROUNDED, padding=(0, 2)))

    def stream(self, text: str) -> None:
        if not self.streaming:
            console.print()
            console.print(Rule(Text("Assistant", style="bold"), style="green"))
            console.print()
            self.streaming = True
        console.print(Text(clean(text)), end="", soft_wrap=True)

    def end(self) -> None:
        if self.streaming:
            console.print()
        self.streaming = False

    def tool_start(self, name: str, arguments: str) -> None:
        self.end()
        panel(f"⏺ {name}", Text(clean(arguments)[:300]), "magenta", "tool call")

    def tool_end(self, name: str, result: str) -> None:
        failed = result.startswith("ERROR")
        lines = clean(result).splitlines()
        body = "\n".join(lines[:8]) + (f"\n… {len(lines) - 8} more lines" if len(lines) > 8 else "")
        panel(f"{'✗' if failed else '✓'} {name}", Text(body[:1500]), "red" if failed else "green")

    def approval(self, name: str, preview: str) -> None:
        lexer = "diff" if name in ("edit_file", "write_file") else "text"
        panel(f"Approve {name}?", Syntax(clean(preview), lexer, word_wrap=True,
                                          background_color="default"), "yellow")
