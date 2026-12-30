from dataclasses import dataclass, field
from typing import Protocol, Callable
import asyncio
import random


# OnText is a function that receives a string and doesn't return anything
OnText = Callable[[str], None]

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str

@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

# handle errors coming from an LLM provider
class ProviderError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable



class Provider(Protocol):
    async def complete(self,messages: list[dict],tools: list[dict])->Reply: ...


class OpenAICompatible:
    def __init__(self, model: str, api_key: str, base_url: str | None = None):
        from openai import AsyncOpenAI
        self.model = model
        # max_retries=0: retrying happens in one place only (Resilient).
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=120)

    async def complete(self, messages, tools, on_text):
        import openai
        try:
            import httpx2 as httpx  # newer openai releases
        except ImportError:
            import httpx
        text, calls, finish = "", {}, None
        try:
            stream = await self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, stream=True)
            async with stream:
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if delta.content:
                        text += delta.content
                        #Passes each text fragment to the terminal as it arrives
                        on_text(delta.content)
                    # A tool call arrives in fragments, joined by index.- code combines tool fragments into one complete tool call.
                    for part in delta.tool_calls or []:
                        call = calls.setdefault(part.index, ToolCall("", "", ""))
                        call.id = part.id or call.id
                        if part.function:
                            call.name += part.function.name or ""
                            call.arguments += part.function.arguments or ""
                    finish = choice.finish_reason or finish #This stores the reason the model finished generating

        except openai.APIStatusError as e:
            raise ProviderError(str(e), e.status_code in (408, 409, 429) or e.status_code >= 500) from e
        except (openai.APIConnectionError, httpx.HTTPError) as e:
            raise ProviderError(str(e), True) from e
        except openai.APIError as e:
            raise ProviderError(str(e)) from e
        if finish is None:
            raise ProviderError("stream ended early", True)
        if finish == "length":
            raise ProviderError("reply hit the output token limit")
        return Reply(text, [calls[i] for i in sorted(calls)])


# Model Fallback
class Resilient:
    """Retries with backoff, then falls back to the next provider."""

    def __init__(self, providers: list[Provider], retries: int = 2, delay: float = 1.0,
                 notify: OnText = print):
        self.providers, self.retries, self.delay, self.notify = providers, retries, delay, notify

    async def complete(self, messages, tools, on_text):
        last = ProviderError("no providers configured")
        for number, provider in enumerate(self.providers):
            if number:
                self.notify("\n[switching to fallback model]")
            for attempt in range(self.retries + 1): #controls how many times the current provider can be called
                emitted = False

                def emit(chunk):
                    nonlocal emitted
                    emitted = True
                    on_text(chunk)

                try:
                    return await provider.complete(messages, tools, emit)
                except ProviderError as e:
                    # After visible output, a retry would print it twice.
                    if emitted or not e.retryable:
                        raise
                    last = e
                    if attempt < self.retries:
                        self.notify(f"\n[{e}; retrying]")
                        await asyncio.sleep(self.delay * 2 ** attempt + random.random() * self.delay)
        raise last