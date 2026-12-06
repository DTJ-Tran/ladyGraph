"""An embedder that calls Google's embedding models on Vertex AI (or the Gemini API) through `google.genai`.

What it does for you, and why. Each point was measured on Vertex AI with these models, or comes from Google's
"Text embeddings API" page:
  * ONE CONTENT PER TEXT. `gemini-embedding-2` treats a list of plain strings as the parts of a single input and
    returns ONE vector for two texts. Sending each text as its own `Content` gives one vector per text, for every
    model. The adapter also refuses an answer whose count differs from the request, so it can never misalign.
  * IT NORMALIZES. `gemini-embedding-001` at 768 values came back with length 0.59, not 1. The `Embedder` contract
    says unit length, so every vector is scaled to length 1 here, whatever the model does.
  * BATCH SIZE BY MODEL. `gemini-embedding-001` accepts one text per request (Google's page). Other models accept
    several; the default is a cautious 5 and you may raise it (the page also states up to 250 per request, 20,000
    tokens in all, 2,048 tokens per text, longer text is cut silently unless `auto_truncate` is turned off).
  * TASK TYPES. A query is embedded with `RETRIEVAL_QUERY` and stored text with `RETRIEVAL_DOCUMENT`, chosen from
    `kind`. Set a task to None to send none (the space name then ends in `+raw`).
  * REGIONS DIFFER BY MODEL. In the test project `gemini-embedding-001` worked in `us-central1` and not in
    `global`, and `gemini-embedding-2` worked in `global` and not in `us-central1`. A 404 "Publisher model ... not
    found" almost always means the wrong `location` for that model.
  * RETRIES. A rate limit (429), timeout (408) or server error (5xx) is retried with doubling waits. A request
    error (400, 401, 403, 404) is not, since a retry cannot fix it.

The vector space is named by `model`: the model, the size when it is cut down, and a marker when the tasks are not
the defaults. Vectors from different spaces must never be compared. Sizes up to 3072 are possible for the Gemini
models and up to 768 for `text-embedding-005`; Google's guide suggests 768, 1536 or 3072 for the Gemini ones.

Sign-in is the same config as the LLM client (`GoogleAuthFields`): the machine's default login, an API key, or a
service account. A config holds no secret.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import time
from collections.abc import Callable, Sequence

from pydantic import field_validator, model_validator

from ladygraph.core.pipeline import EmbedKind
from ladygraph.embedding.base import EmbeddingError, check_vectors, normalize
from ladygraph.llm.auth import GoogleAuthError, build_genai_client, is_permanent_error
from ladygraph.llm.base import GoogleAuthFields, check_google_auth

DEFAULT_QUERY_TASK = "RETRIEVAL_QUERY"
DEFAULT_DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"


class VertexEmbeddingConfig(GoogleAuthFields):
    model: str                                      # e.g. "gemini-embedding-001", "gemini-embedding-2", "text-multilingual-embedding-002"
    dimensions: int | None = None                   # cut the vector to this size; None keeps the model's own size
    batch_size: int | None = None                   # texts per request; None: 1 for gemini-embedding-001, else 5
    query_task: str | None = DEFAULT_QUERY_TASK     # None sends no task type
    document_task: str | None = DEFAULT_DOCUMENT_TASK
    auto_truncate: bool = True                      # False: a text over the model's limit fails instead of being cut
    attempts: int = 3                               # requests per batch before giving up on a transient failure
    backoff_s: float = 1.0                          # doubles after each failed attempt
    timeout_s: float = 60.0                         # per request

    @field_validator("dimensions", "batch_size", "attempts")
    @classmethod
    def _positive(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("must be at least 1")
        return value

    @model_validator(mode="after")
    def _check_auth(self) -> "VertexEmbeddingConfig":
        check_google_auth(self)
        return self

    @property
    def effective_batch_size(self) -> int:
        if self.batch_size is not None:
            return self.batch_size
        return 1 if self.model.startswith("gemini-embedding-001") else 5


class VertexEmbedder:
    """`Embedder` over a Google embedding model. Failures raise `EmbeddingError`."""

    def __init__(self, config: VertexEmbeddingConfig, *, client=None, sleep: Callable[[float], None] = time.sleep):
        self.config = config
        self.dimensions: int | None = config.dimensions
        self.model = self._space_name()
        self.calls = 0                  # requests sent, retries included
        self.retries = 0                # extra requests after a transient failure
        self.texts = 0                  # texts embedded
        self._client = client           # built on first use from the config, unless given (tests give a fake)
        self._sleep = sleep

    def _space_name(self) -> str:
        c = self.config
        name = f"vertex/{c.model}"
        if c.dimensions:
            name += f"@{c.dimensions}"
        if (c.query_task, c.document_task) == (None, None):
            name += "+raw"
        elif (c.query_task, c.document_task) != (DEFAULT_QUERY_TASK, DEFAULT_DOCUMENT_TASK):
            name += "+tasks-" + hashlib.sha1(f"{c.query_task}\n{c.document_task}".encode()).hexdigest()[:6]
        return name

    def _get_client(self):
        if self._client is None:
            try:
                self._client = build_genai_client(self.config)
                if self._client is None:                      # nothing set: the library reads the environment
                    from google import genai
                    self._client = genai.Client()
            except GoogleAuthError as exc:
                raise EmbeddingError(str(exc)) from None
            except Exception as exc:                          # the library's own errors for a missing key or project
                raise EmbeddingError(f"cannot sign in to Google: {exc}") from exc
        return self._client

    def _request_config(self, task: str | None):
        from google.genai import types
        return types.EmbedContentConfig(
            task_type=task, output_dimensionality=self.config.dimensions,
            auto_truncate=None if self.config.auto_truncate else False,
            http_options=types.HttpOptions(timeout=int(self.config.timeout_s * 1000)))

    def _call(self, texts: list[str], task: str | None) -> list[list[float]]:
        """One request for `texts`, retried on a transient failure, returned as checked unit vectors."""
        from google.genai import types
        contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]     # one input per text, see the header
        client, request_config = self._get_client(), self._request_config(task)
        last: Exception | None = None
        for attempt in range(self.config.attempts):
            if attempt:
                self.retries += 1
                self._sleep(self.config.backoff_s * 2 ** (attempt - 1))
            self.calls += 1
            try:
                response = client.models.embed_content(model=self.config.model, contents=contents, config=request_config)
                break
            except Exception as exc:                          # provider errors have no common base class
                last = exc
                if is_permanent_error(exc):
                    raise EmbeddingError(f"{self.config.model}: {exc!r}") from exc
        else:
            raise EmbeddingError(f"{self.config.model}: failed after {self.config.attempts} attempts: {last!r}") from last
        vectors = [list(e.values or []) for e in (response.embeddings or [])]
        for i, vector in enumerate(vectors):              # before normalize(), which would turn a NaN vector into zeros
            if not all(math.isfinite(x) for x in vector):
                raise EmbeddingError(f"{self.config.model}: vector {i} has a NaN or infinite value")
        checked = check_vectors([normalize(v) for v in vectors], len(texts), self.dimensions)
        if self.dimensions is None and checked:
            self.dimensions = len(checked[0])                 # learned from the first answer; the model name is unchanged
        self.texts += len(texts)
        return checked

    # ---- Embedder
    def embed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        task = self.config.query_task if kind == "query" else self.config.document_task
        result: list[list[float] | None] = [None] * len(texts)
        todo = [(i, t) for i, t in enumerate(texts) if t.strip()]
        size = self.config.effective_batch_size
        for start in range(0, len(todo), size):
            chunk = todo[start:start + size]
            for (i, _), vector in zip(chunk, self._call([t for _, t in chunk], task)):
                result[i] = vector
        if any(v is None for v in result):                    # blank texts are not sent: they match nothing
            if self.dimensions is None:
                self._call(["dimension probe"], task)
            result = [v if v is not None else [0.0] * self.dimensions for v in result]
        return result  # type: ignore[return-value]

    async def aembed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts, kind=kind)

    def close(self) -> None:
        self._client = None

    def __enter__(self) -> "VertexEmbedder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
