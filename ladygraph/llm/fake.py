"""A scripted client for tests: no network, no ADK."""
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from ladygraph.llm.base import LlmUsage, T

Reply = BaseModel | Exception | Callable[[str, str, type], BaseModel]


class FakeLlmClient:
    """Returns canned replies in order and records every request.

    A reply is an instance of the schema, an exception to raise, or a function of
    (system, prompt, schema) that returns an instance.
    """

    def __init__(self, replies: list[Reply] | None = None, model: str = "fake/model"):
        self.model = model
        self.usage = LlmUsage()
        self.replies: list[Reply] = list(replies or [])
        self.requests: list[dict[str, Any]] = []

    async def acomplete(self, system: str, prompt: str, schema: type[T]) -> T:
        self.requests.append({"system": system, "prompt": prompt, "schema": schema})
        self.usage.calls += 1
        if not self.replies:
            raise AssertionError("FakeLlmClient has no reply left for this request")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply) and not isinstance(reply, BaseModel):
            reply = reply(system, prompt, schema)
        if not isinstance(reply, schema):
            raise AssertionError(f"reply is {type(reply).__name__}, the request asked for {schema.__name__}")
        return reply

    def complete(self, system: str, prompt: str, schema: type[T]) -> T:
        import asyncio
        return asyncio.run(self.acomplete(system, prompt, schema))

    def complete_text(self, system: str, prompt: str) -> str:
        """The plain-text request: a reply is a string, an exception to raise, or a function of (system, prompt, None) that returns a string."""
        self.requests.append({"system": system, "prompt": prompt, "schema": None})
        self.usage.calls += 1
        if not self.replies:
            raise AssertionError("FakeLlmClient has no reply left for this request")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply) and not isinstance(reply, BaseModel):
            reply = reply(system, prompt, None)
        if not isinstance(reply, str):
            raise AssertionError(f"reply is {type(reply).__name__}, a plain-text request needs a string")
        return reply
