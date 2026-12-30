import os
import re
from contextlib import AsyncExitStack

from .tools import Tool


def wrap(server: str, session, remote) -> Tool:
    '''this function coverts a remote MCP tool to a local tool that our agent can understand and execute.'''
    async def run(**args):
        result = await session.call_tool(remote.name, args, read_timeout_seconds=60)
        text = "\n".join(getattr(c, "text", f"[{c.type} content omitted]") for c in result.content)
        return f"ERROR: {text}" if result.is_error else text

    name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}__{remote.name}")[:64]
    # mutating=True: we can't know what a remote tool does, so always ask.
    return Tool(name, (remote.description or "")[:1000], {}, run, mutating=True,
                raw_schema=remote.input_schema)


def expand(value):
    """Replace placeholder ${NAME} with an environment variable, so tokens stay out of the config file."""
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if not isinstance(value, str):
        return value

    def lookup(match):
        if match[1] not in os.environ:
            raise ValueError(f"environment variable {match[1]} is not set")
        return os.environ[match[1]]

    return re.sub(r"\$\{(\w+)\}", lookup, value)


async def open_transport(stack: AsyncExitStack, config: dict):
    '''connect to a remote or local mcp server'''
    if "url" in config:
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
        client = await stack.enter_async_context(create_mcp_http_client(headers=config.get("headers")))
        return await stack.enter_async_context(streamable_http_client(config["url"], http_client=client))
    from mcp import StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=config["command"], args=config.get("args", []),
                                   env=config.get("env"))  # your API keys are not passed on
    return await stack.enter_async_context(stdio_client(params))


async def connect(stack: AsyncExitStack, servers: dict, notify=print) -> list[Tool]:
    """connecting to multiple MCP servers, discovering the tools available on each server"""
    if not servers:
        return []
    from mcp import ClientSession
    from mcp.types import PaginatedRequestParams

    tools = []
    for server, config in servers.items():
        own = AsyncExitStack()
        try:
            read, write = await open_transport(own, expand(config))
            session = await own.enter_async_context(ClientSession(read, write, read_timeout_seconds=30))
            await session.initialize()
            found, cursor = [], None
            #retrieve tools in multiple steps
            while True:
                page = await session.list_tools(
                    params=PaginatedRequestParams(cursor=cursor) if cursor else None)
                found += [wrap(server, session, t) for t in page.tools]
                if not (cursor := page.next_cursor):
                    break
        except Exception as e:
            notify(f"MCP server {server!r} failed to start: {e}")
            try:
                await own.aclose()
            except Exception:
                pass
            continue
        stack.push_async_exit(own)
        tools += found
        notify(f"MCP server {server!r}: {len(found)} tools")
    return tools
