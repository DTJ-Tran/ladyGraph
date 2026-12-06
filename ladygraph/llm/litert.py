"""An LlmClient that runs a LiteRT-LM model on this machine (Gemma 4 E2B as a `.litertlm` file), for work that should not leave it:
quick translation, short extraction. It is the local counterpart of `AdkLlmClient`, and takes the same `complete` / `acomplete` calls.

Facts it relies on, from running the engine on a Mac (Gemma 4 E2B, GPU):
  * Structured output is constrained decoding. `create_conversation(constrained_decoding_config=LL_GUIDANCE)` plus
    `send_message(response_format=ResponseFormat.json(schema))` makes the model emit JSON that matches the schema. Without it the model
    answered in a fence and with its own key names ("translation" for "english"), which no repair step fixes. The raw pydantic schema of the
    extraction answer (nested models, `$ref`, enums, `maxItems`, `maxLength`) was accepted as it is, and every answer validated.
  * It is reproducible: greedy sampling (top_k 1, temperature 0, fixed seed) gave the same answer on repeated calls.
  * It is not fast. Loading takes about 4 s; a short translation about 4 s, an extraction of a passage 12 to 16 s on the GPU.
  * The engine is not thread-safe, so one lock serializes calls. `acomplete` runs the call in a thread.
  * A call is a fresh conversation: nothing is remembered between calls, so every prompt must carry its own context.

When a schema cannot be constrained (the engine refuses it), the client falls back for that schema to an instruction in the system prompt
plus the same validate-and-repair step the other backends use, and logs it once. Either way the answer is validated against the pydantic
class, so a caller never sees an object that does not match.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Literal, Protocol

from pydantic import ValidationError

from ladygraph.llm.base import LlmConfig, LlmError, LlmOutputError, LlmUsage, T
from ladygraph.llm.structured import json_instruction, strip_fence

log = logging.getLogger("ladygraph.llm.litert")


class _Engine(Protocol):
    """What the client needs from an engine. The LiteRT-LM one is below; tests pass a fake."""
    def generate(self, system: str, prompt: str, json_schema: dict | None, max_output_tokens: int | None) -> str: ...
    def close(self) -> None: ...


class _LiteRtLmEngine:
    def __init__(self, model_path: str, backend: str, cache_dir: str | None, speculative_decoding: bool,
                 thinking: Literal["default", "off", "on"]):
        try:
            import litert_lm
        except ImportError as exc:
            raise LlmError("litert_lm is not installed here (pip install litert-lm-api)") from exc
        backends = {"cpu": litert_lm.Backend.CPU, "gpu": litert_lm.Backend.GPU, "npu": litert_lm.Backend.NPU}
        if backend not in backends:
            raise ValueError(f"device must be one of {sorted(backends)}, got {backend!r}")
        if not Path(model_path).is_file():
            raise LlmError(f"model file not found: {model_path}")
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
        litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
        extra = {"enable_speculative_decoding": True} if speculative_decoding else {}
        self._lm = litert_lm
        self._engine = litert_lm.engine.Engine(model_path=model_path, backend=backends[backend](), cache_dir=cache_dir, **extra)
        self._thinking = thinking

    def generate(self, system: str, prompt: str, json_schema: dict | None, max_output_tokens: int | None) -> str:
        lm = self._lm
        options: dict = {"system_message": system, "sampler_config": lm.SamplerConfig(top_k=1, temperature=0.0, seed=0)}
        if max_output_tokens:
            options["max_output_tokens"] = max_output_tokens
        if self._thinking != "default":
            options["thinking_config"] = lm.ThinkingConfig(enable_thinking=self._thinking == "on")
        send: dict = {}
        if json_schema is not None:
            options["constrained_decoding_config"] = lm.ConstrainedDecodingConfig(
                enable=True, provider=lm.LiteRtLmConstraintProviderType.LL_GUIDANCE)
            send["response_format"] = lm.ResponseFormat.json(json_schema)
        with self._engine.create_conversation(**options) as conversation:
            message = conversation.send_message(prompt, **send)
        return "".join(part.get("text", "") for part in message["content"] if part.get("type", "text") == "text")

    def close(self) -> None:
        close = getattr(self._engine, "close", None)
        if close:
            close()


class LiteRtLlmClient:
    def __init__(self, model_path: str | Path, *, device: str = "cpu", max_output_tokens: int = 2048, repair_attempts: int = 1,
                 constrained: bool = True, thinking: Literal["default", "off", "on"] = "default", speculative_decoding: bool = False,
                 cache_dir: str | Path | None = None, engine: _Engine | None = None):
        self.model = Path(model_path).name        # the file name names the model, as the embedder's `model` names its vector space
        self.usage = LlmUsage()
        self.max_output_tokens = max_output_tokens
        self.repair_attempts = repair_attempts
        self._model_path, self._device, self._constrained = str(model_path), device, constrained
        self._thinking, self._speculative, self._cache_dir = thinking, speculative_decoding, str(cache_dir) if cache_dir else None
        self._unconstrained: set[str] = set()       # schemas the engine refused to constrain: answered by instruction instead
        self._engine = engine
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, config: LlmConfig, **kwargs) -> "LiteRtLlmClient":
        if config.backend != "litert":
            raise ValueError(f"LiteRtLlmClient needs backend='litert', got {config.backend!r}")
        return cls(config.model, device=config.device, max_output_tokens=config.max_output_tokens,
                   repair_attempts=config.repair_attempts, thinking=config.thinking, **kwargs)

    def _get_engine(self) -> _Engine:
        if self._engine is None:
            self._engine = _LiteRtLmEngine(self._model_path, self._device, self._cache_dir, self._speculative, self._thinking)
        return self._engine

    # --- LlmClient ---

    def complete(self, system: str, prompt: str, schema: type[T]) -> T:
        with self._lock:
            engine = self._get_engine()
            name = schema.__name__
            error: ValidationError | ValueError | None = None
            for attempt in range(self.repair_attempts + 1):
                text = self._generate(engine, system, prompt, schema, name)
                try:
                    return schema.model_validate_json(strip_fence(text))
                except (ValidationError, ValueError) as exc:
                    error = exc
                    if attempt < self.repair_attempts:
                        self.usage.repairs += 1
                        prompt = (f"{prompt}\n\nYour previous answer was:\n{text}\nIt does not match the schema:\n{error}\n"
                                  "Return the corrected JSON only.")
            raise LlmOutputError(f"{self.model}: answer does not match {name}: {error}")

    async def acomplete(self, system: str, prompt: str, schema: type[T]) -> T:
        return await asyncio.to_thread(self.complete, system, prompt, schema)

    def complete_text(self, system: str, prompt: str) -> str:
        """Plain text, no schema. For free-form output such as numbered lines: a small model often cannot wrap several lines in a JSON string
        (one measured answer was cut off before its closing brace), and the structured path would then fail a translation that was fine."""
        with self._lock:
            engine = self._get_engine()
            self.usage.calls += 1
            try:
                return engine.generate(system, prompt, None, self.max_output_tokens).strip()
            except LlmError:
                raise
            except Exception as exc:
                raise LlmError(f"{self.model}: generation failed: {exc}") from exc

    async def acomplete_text(self, system: str, prompt: str) -> str:
        return await asyncio.to_thread(self.complete_text, system, prompt)

    def _generate(self, engine: _Engine, system: str, prompt: str, schema: type[T], name: str) -> str:
        self.usage.calls += 1
        if self._constrained and name not in self._unconstrained:
            try:
                return engine.generate(system, prompt, schema.model_json_schema(), self.max_output_tokens)
            except Exception as exc:                  # the engine refused this schema: answer it by instruction from now on
                log.warning("%s: the engine could not constrain %s (%s); using an instruction and the repair step", self.model, name, exc)
                self._unconstrained.add(name)
                self.usage.calls += 1
        try:
            return engine.generate(f"{system}\n\n{json_instruction(schema)}", prompt, None, self.max_output_tokens)
        except LlmError:
            raise
        except Exception as exc:
            raise LlmError(f"{self.model}: generation failed: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None

    def __enter__(self) -> "LiteRtLlmClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
