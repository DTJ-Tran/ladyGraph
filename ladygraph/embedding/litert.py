"""An embedder that runs a LiteRT-LM embedding model on this machine (EmbeddingGemma 270M `.litertlm`).

Facts it relies on, from the EmbeddingGemma model card and from running the engine:
  * The model is multilingual (100+ languages) and reads Vietnamese directly, so nothing is translated.
  * Vectors have 768 values. Matryoshka sizes 512, 256 and 128 are supported: the engine truncates and re-normalizes.
  * It was trained with prompts. A query is `task: search result | query: {text}` and a stored document is
    `title: none | text: {text}`. They are applied here by default, from `kind`. On our 7-case placement test and a
    5-text relevance test they changed no top choice and widened some margins slightly, so they are a safe default
    and not a measured gain. Set a template to None to embed the raw text.
  * The input limit is about 2K tokens. The engine fails on longer text unless told to truncate, so this adapter
    asks for truncation.
  * On a CPU a batch costs roughly 100 to 300 ms per text. Loading takes about 1.5 s.

The engine is not thread-safe, so one lock serializes calls. The vector space is named by `model`: the file, the
vector size when it is cut down, and a marker when the prompts are not the defaults. Vectors from different
spaces must never be compared.

By default the engine writes cache files next to the model file. Pass `cache_dir` to keep that folder clean.
"""
from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from ladygraph.core.pipeline import EmbedKind
from ladygraph.embedding.base import EmbeddingError, check_vectors

DEFAULT_QUERY_PROMPT = "task: search result | query: {text}"
DEFAULT_DOCUMENT_PROMPT = "title: none | text: {text}"


class _Engine(Protocol):
    """What the adapter needs from an engine. The LiteRT one is below; tests pass a fake."""
    def batch(self, texts: list[str]) -> list[list[float]]: ...
    def close(self) -> None: ...


class _LiteRtEngine:
    def __init__(self, model_path: str, backend: str, cache_dir: str | None, output_size: int | None):
        try:
            import litert_lm
        except ImportError as exc:
            raise EmbeddingError("litert_lm is not installed here (pip install litert-lm-api)") from exc
        backends = {"cpu": litert_lm.Backend.CPU, "gpu": litert_lm.Backend.GPU, "npu": litert_lm.Backend.NPU}
        if backend not in backends:
            raise ValueError(f"backend must be one of {sorted(backends)}, got {backend!r}")
        if not Path(model_path).is_file():
            raise EmbeddingError(f"model file not found: {model_path}")
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)      # the engine fails on a folder that does not exist
        self._engine = litert_lm.EmbeddingEngine(model_path, backend=backends[backend](), cache_dir=cache_dir)
        self._options = litert_lm.EmbeddingOptions(
            normalize=True, output_size=output_size,
            input_overflow_strategy=litert_lm.InputOverflowStrategy.TRUNCATE)

    def batch(self, texts: list[str]) -> list[list[float]]:
        return [r.embedding for r in self._engine.compute_embedding_batch(texts, self._options)]

    def close(self) -> None:
        self._engine.close()


class LiteRtEmbedder:
    """`Embedder` over a local LiteRT-LM embedding model. Failures raise `EmbeddingError`."""

    def __init__(self, model_path: str | Path, *, backend: str = "cpu", dimensions: int | None = None,
                 cache_dir: str | Path | None = None, batch_size: int = 16,
                 query_prompt: str | None = DEFAULT_QUERY_PROMPT,
                 document_prompt: str | None = DEFAULT_DOCUMENT_PROMPT,
                 engine_factory: Callable[[], _Engine] | None = None):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        for template in (query_prompt, document_prompt):
            if template is not None and "{text}" not in template:
                raise ValueError("a prompt template must contain {text}")
        self.model_path = str(model_path)
        self.batch_size = batch_size
        self.query_prompt, self.document_prompt = query_prompt, document_prompt
        self.dimensions: int | None = dimensions
        self.model = self._space_name(dimensions)
        self._factory = engine_factory or (lambda: _LiteRtEngine(
            self.model_path, backend, str(cache_dir) if cache_dir else None, dimensions))
        self._engine: _Engine | None = None
        self._lock = threading.Lock()

    def _space_name(self, dimensions: int | None) -> str:
        name = f"litert/{Path(self.model_path).stem}"
        if dimensions:
            name += f"@{dimensions}"
        if (self.query_prompt, self.document_prompt) == (None, None):
            name += "+raw"
        elif (self.query_prompt, self.document_prompt) != (DEFAULT_QUERY_PROMPT, DEFAULT_DOCUMENT_PROMPT):
            digest = hashlib.sha1(f"{self.query_prompt}\n{self.document_prompt}".encode()).hexdigest()[:6]
            name += f"+prompts-{digest}"
        return name

    def _prompted(self, kind: EmbedKind, text: str) -> str:
        template = self.query_prompt if kind == "query" else self.document_prompt
        return text if template is None else template.replace("{text}", text)

    def _get_engine(self) -> _Engine:
        if self._engine is None:
            self._engine = self._factory()
        return self._engine

    def _run(self, engine: _Engine, texts: list[str]) -> list[list[float]]:
        try:
            vectors = engine.batch(texts)
        except EmbeddingError:
            raise
        except Exception as exc:                          # the engine raises RuntimeError and its own types
            raise EmbeddingError(f"LiteRT embedding failed: {exc}") from exc
        checked = check_vectors(vectors, len(texts), self.dimensions)
        if self.dimensions is None and checked:
            self.dimensions = len(checked[0])             # learned from the first answer; the model name is unchanged
        return checked

    # ---- Embedder
    def embed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        result: list[list[float] | None] = [None] * len(texts)
        todo = [(i, self._prompted(kind, t)) for i, t in enumerate(texts) if t.strip()]
        with self._lock:
            engine = self._get_engine()
            for start in range(0, len(todo), self.batch_size):
                chunk = todo[start:start + self.batch_size]
                for (i, _), vector in zip(chunk, self._run(engine, [p for _, p in chunk])):
                    result[i] = vector
            if any(v is None for v in result):            # blank texts: nothing to match, so the zero vector
                if self.dimensions is None:
                    self._run(engine, [self._prompted(kind, "dimension probe")])
                result = [v if v is not None else [0.0] * self.dimensions for v in result]
        return result  # type: ignore[return-value]

    async def aembed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts, kind=kind)

    # ---- lifecycle
    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None

    def __enter__(self) -> "LiteRtEmbedder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
