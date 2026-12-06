"""`LlmClient` on top of ADK models: `google.adk.models.Gemini` or `LiteLlm` (a LiteLLM endpoint).

The client calls the model directly (`BaseLlm.generate_content_async`). It does not run an ADK
agent, because the extractor, not the model, decides what happens next.
"""
import asyncio
import os

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.genai import types
from pydantic import ValidationError

from ladygraph.llm.auth import GoogleAuthError, build_genai_client, is_permanent_error, service_account_credentials  # noqa: F401
from ladygraph.llm.base import LlmClient, LlmConfig, LlmError, LlmOutputError, LlmUsage, T
from ladygraph.llm.structured import strip_fence



def build_model(config: LlmConfig) -> BaseLlm:
    """The ADK model object for `config`. Imports are local so a missing backend fails only when used."""
    api_key = os.environ.get(config.api_key_env, "") if config.api_key_env else ""
    if config.backend == "gemini":
        from google.adk.models.google_llm import Gemini
        client = build_genai_client(config)
        if client is None:
            return Gemini(model=config.model)       # key or Vertex login come from the environment
        return Gemini(model=config.model, client=client)
    from google.adk.models.lite_llm import LiteLlm
    # An OpenAI-compatible server (SGLang, vLLM, a LiteLLM proxy) is reached through the `openai/` provider,
    # even when its model name has a slash, as in `google/gemma-4-E4B-it`.
    if config.api_base and not config.model.startswith("openai/"):
        name = f"openai/{config.model}"
    else:
        name = config.model
    # A LiteLLM proxy without a master key accepts any key, but the client insists on one.
    return LiteLlm(model=name, api_base=config.api_base, api_key=api_key or "sk-none")


def relaxed_json_schema(schema: type[T]) -> dict | None:
    """The schema as JSON without `maxItems`/`minItems` on lists of objects, or None when there is nothing to remove.

    Gemini on Vertex AI refuses a schema it finds too complex with a bare "400 INVALID_ARGUMENT". Measured: the
    extraction schema (two lists of objects, each with enums and string limits) was refused at `maxItems` 30 and
    accepted at 20, and the limit depends on the rest of the schema. So the bound is left out of what is SENT. It
    is still enforced: the answer is validated against the real pydantic class, and an answer with too many items
    goes through the repair step, as any other schema mismatch does. Lists of plain values keep their bounds.
    """
    document = schema.model_json_schema()
    changed = False

    def walk(node) -> None:
        nonlocal changed
        if isinstance(node, dict):
            items = node.get("items")
            if node.get("type") == "array" and isinstance(items, dict) and ("$ref" in items or items.get("type") == "object"):
                for bound in ("maxItems", "minItems"):
                    if bound in node:
                        del node[bound]
                        changed = True
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(document)
    return document if changed else None


_strip_fence = strip_fence                 # shared with the other backends (llm/structured.py), kept under its old name for the tests


_is_permanent = is_permanent_error          # kept under its old name for the tests


def _thoughts_of(response) -> str:
    parts = response.content.parts if response.content and response.content.parts else []
    return "".join(p.text for p in parts if p.text and p.thought)


def _text_of(response) -> str:
    parts = response.content.parts if response.content and response.content.parts else []
    return "".join(p.text for p in parts if p.text and not p.thought)


class AdkLlmClient:
    def __init__(self, model: BaseLlm, config: LlmConfig, sleep=asyncio.sleep):
        self._llm = model
        self.config = config
        self.model = config.model
        self.usage = LlmUsage()
        self.last_thoughts = ""                   # thinking text of the latest answer, for debugging
        self._loop: asyncio.AbstractEventLoop | None = None   # one loop for every sync call (see complete)
        self._sleep = sleep                       # replaced in tests so backoff costs no time

    # --- LlmClient ---

    async def acomplete(self, system: str, prompt: str, schema: type[T]) -> T:
        contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]
        error: ValidationError | ValueError | None = None
        for attempt in range(self.config.repair_attempts + 1):
            text = await self._generate(self._request(system, contents, schema))
            try:
                return schema.model_validate_json(_strip_fence(text))
            except (ValidationError, ValueError) as exc:
                error = exc
                if attempt < self.config.repair_attempts:
                    self.usage.repairs += 1
                    contents = contents + [
                        types.Content(role="model", parts=[types.Part(text=text)]),
                        types.Content(role="user", parts=[types.Part(
                            text=f"That answer does not match the schema:\n{exc}\nReturn the corrected JSON only.")]),
                    ]
        raise LlmOutputError(f"{self.model}: answer does not match {schema.__name__}: {error}")

    def complete(self, system: str, prompt: str, schema: type[T]) -> T:
        """Sync wrapper. It keeps one event loop for the client's lifetime: `asyncio.run` per call would
        close the loop each time, and LiteLLM's background logging task is bound to the loop it started on."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if self._loop is None or self._loop.is_closed():
                self._loop = asyncio.new_event_loop()
            return self._loop.run_until_complete(self.acomplete(system, prompt, schema))
        raise RuntimeError("complete() called inside a running event loop; await acomplete() instead")

    def close(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            self._loop.close()

    # --- internals ---

    def _request(self, system: str, contents: list[types.Content], schema: type[T]) -> LlmRequest:
        thinking_config, extra_body = self._thinking_settings()
        shape: dict = {"response_schema": schema}
        if self.config.backend == "gemini":
            relaxed = relaxed_json_schema(schema)
            if relaxed is not None:
                shape = {"response_json_schema": relaxed}
        return LlmRequest(
            model=self._llm.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                response_mime_type="application/json",
                **shape,
                thinking_config=thinking_config,
                http_options=types.HttpOptions(extra_body=extra_body) if extra_body else None,
            ),
        )

    def _thinking_settings(self) -> tuple[types.ThinkingConfig | None, dict | None]:
        """(ThinkingConfig for Gemini, extra request body for an OpenAI-compatible server).

        ADK's LiteLlm ignores `thinking_config`, so for that backend the switch travels in `extra_body`.
        """
        c = self.config
        body = dict(c.extra_body) if c.extra_body else {}
        thinking_config = None
        if c.backend == "gemini":
            if c.thinking == "off":
                thinking_config = types.ThinkingConfig(thinking_budget=0)
            elif c.thinking == "on":
                thinking_config = types.ThinkingConfig(include_thoughts=True, thinking_budget=c.thinking_budget)
        elif c.thinking != "default":
            kwargs = dict(body.get("chat_template_kwargs") or {})
            kwargs.setdefault("enable_thinking", c.thinking == "on")
            body["chat_template_kwargs"] = kwargs
        return thinking_config, body or None

    async def _generate(self, request: LlmRequest) -> str:
        """One answer's text. Retries transient failures with exponential backoff."""
        last: Exception | None = None
        for attempt in range(self.config.attempts):
            if attempt:
                self.usage.retries += 1
                await self._sleep(self.config.backoff_s * 2 ** (attempt - 1))
            self.usage.calls += 1
            try:
                return await asyncio.wait_for(self._final_text(request), self.config.timeout_s)
            except asyncio.CancelledError:
                raise
            except Exception as exc:              # provider errors have no common base class
                last = exc
                if _is_permanent(exc):
                    raise LlmError(f"{self.model}: {exc!r}") from exc
        raise LlmError(f"{self.model}: failed after {self.config.attempts} attempts: {last!r}") from last

    async def _final_text(self, request: LlmRequest) -> str:
        final = None
        async for response in self._llm.generate_content_async(request, stream=False):
            if not response.partial:
                final = response
        if final is None:
            raise LlmError("no response")
        if final.error_code or final.error_message:
            raise LlmError(f"{final.error_code}: {final.error_message}")
        usage = final.usage_metadata
        if usage:
            self.usage.prompt_tokens += usage.prompt_token_count or 0
            self.usage.output_tokens += usage.candidates_token_count or 0
            self.usage.thought_tokens += usage.thoughts_token_count or 0
        self.last_thoughts = _thoughts_of(final)
        text = _text_of(final)
        if not text:
            raise LlmError("empty answer")
        return text


def create_client(config: LlmConfig) -> LlmClient:
    """The client for `config`: a LiteRT-LM model on this machine for backend="litert", else an ADK model (Gemini or a LiteLLM endpoint)."""
    if config.backend == "litert":
        from ladygraph.llm.litert import LiteRtLlmClient
        return LiteRtLlmClient.from_config(config)
    return AdkLlmClient(build_model(config), config)
