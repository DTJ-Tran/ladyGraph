"""A decider for System One style decision endpoints: `POST /v1/systemone` (Cloudflare Clef, Kev, a PPLX decider, or
any model that SGLang serves through that route).

How the two questions map onto the endpoint:
  pick   one `choice` question. The options are the `criteria` (name to description). There is no native 'none of
         the options', so when `allow_other` is true an explicit extra option is sent and mapped back to `key=None`.
  score  one `noul` question per text, sent as concurrent requests. The state holds the query and the text, and
         the answer is P(yes) in [0, 1]. The questions of one request share a single state, so a pair needs its
         own request.

The questions travel with every request, so there is no setup step and no reload: any option set works at once.

Option names. Models may read them, so an option is named by its `label` when it has one, else by its `key`.
The server refuses blank names, names with line breaks, and names that repeat after trimming and case folding.
The adapter cleans whitespace, and when names still collide it falls back to positional names (`option 1`, ...)
for the whole call. Clef gave identical answers with opaque ids as names, so the fallback costs it nothing.

Calls can be slow after idle (a GPU container restoring from a snapshot). The default timeout is 300 s, and
connection errors, timeouts, 408, 429 and 5xx are retried with backoff. Other 4xx answers (400 and 422 mean the
request itself is wrong) are not retried.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from ladygraph.decision.base import OTHER, DecisionError, Option, Pick, check_options

OTHER_NAME = "none of the above"
OTHER_DESCRIPTION = "None of the other options fit this text"
DEFAULT_PICK_INSTRUCTIONS = "Choose the option that fits the text best."
DEFAULT_SCORE_INSTRUCTIONS = "Does the text directly answer the question?"
MAX_OPTIONS = 255                       # the endpoint's limit for a choice question
_RETRY_STATUS = {408, 429}


def _clean(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip()


def option_names(options: Sequence[Option], allow_other: bool) -> tuple[list[str], str | None]:
    """Server-safe names for the options, and the name of the 'none of the above' option (None when not offered)."""
    names = [_clean(o.label or o.key) or _clean(o.key) for o in options]
    folded = [n.casefold() for n in names]
    if not all(names) or len(set(folded)) != len(folded):
        names = [f"option {i}" for i in range(1, len(options) + 1)]
    other = None
    if allow_other:
        other = OTHER_NAME
        while other.casefold() in {n.casefold() for n in names}:
            other += " (other)"
    return names, other


def pick_request(model: str, text: str, options: Sequence[Option], allow_other: bool,
                 instructions: str) -> tuple[dict[str, Any], dict[str, str | None]]:
    """The request body, and the map from option name back to key (None is the 'other' answer)."""
    names, other = option_names(options, allow_other)
    if len(names) + (other is not None) > MAX_OPTIONS:
        raise ValueError(f"a choice question takes at most {MAX_OPTIONS} options")
    criteria = {n: o.description for n, o in zip(names, options)}
    back: dict[str, str | None] = {n: o.key for n, o in zip(names, options)}
    if other is not None:
        criteria[other] = OTHER_DESCRIPTION
        back[other] = None
    body = {"model": model, "state": text,
            "questions": {"q": {"type": "choice", "instructions": instructions or DEFAULT_PICK_INSTRUCTIONS,
                                "criteria": criteria}}}
    return body, back


def parse_pick(response: Any, back: dict[str, str | None]) -> Pick:
    answer = _answer(response, "q")
    probs, winner = answer.get("probabilities"), answer.get("choice")
    if not isinstance(probs, dict) or winner not in back or set(probs) != set(back):
        raise DecisionError(f"unexpected choice answer: {str(answer)[:200]}")
    total = sum(probs.values()) or 1.0
    ordered = [n for n in back if back[n] is not None] + [n for n in back if back[n] is None]
    probabilities = {(back[n] if back[n] is not None else OTHER): probs[n] / total for n in ordered}
    key = back[winner]
    return Pick(key=key, probabilities=probabilities,
                confidence=float(answer.get("confidence", probs[winner] / total)))


def score_request(model: str, query: str, text: str, instructions: str) -> dict[str, Any]:
    return {"model": model, "state": f"Question: {query}\n\nText: {text}",
            "questions": {"r": {"type": "noul", "instructions": instructions or DEFAULT_SCORE_INSTRUCTIONS}}}


def parse_score(response: Any) -> float:
    value = _answer(response, "r").get("noul")
    if not isinstance(value, (int, float)):
        raise DecisionError(f"unexpected noul answer: {str(response)[:200]}")
    return min(1.0, max(0.0, float(value)))


def _answer(response: Any, qid: str) -> dict[str, Any]:
    try:
        answer = response["answers"][qid]
        if isinstance(answer, dict):
            return answer
    except (KeyError, TypeError):
        pass
    raise DecisionError(f"unexpected response: {str(response)[:200]}")


class SystemOneDecider:
    """`Decider` over a System One endpoint. Failures raise `DecisionError`."""

    def __init__(self, base_url: str, *, model: str = "Cloudflare/clef-flash", timeout_s: float = 300.0,
                 attempts: int = 3, backoff_s: float = 1.0, max_concurrency: int = 10,
                 api_key_env: str | None = None, score_instructions: str = DEFAULT_SCORE_INSTRUCTIONS,
                 transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 asleep: Callable[[float], Any] = asyncio.sleep):
        self.base_url = base_url.rstrip("/")
        self.endpoint_model = model
        self.model = f"system-one/{model}"
        self.attempts, self.backoff_s, self.max_concurrency = attempts, backoff_s, max_concurrency
        self.score_instructions = score_instructions
        self._timeout = httpx.Timeout(timeout_s, connect=30.0)
        self._headers = {"Content-Type": "application/json"}
        if api_key_env and os.environ.get(api_key_env):
            self._headers["Authorization"] = f"Bearer {os.environ[api_key_env]}"
        self._transport, self._sleep, self._asleep = transport, sleep, asleep
        self._client: httpx.Client | None = None
        self.requests = 0                     # HTTP requests sent, retries included

    # ---- transport
    def _sync_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout, headers=self._headers, transport=self._transport)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "SystemOneDecider":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _url(self) -> str:
        return f"{self.base_url}/v1/systemone"

    def _fail(self, response: httpx.Response) -> DecisionError:
        return DecisionError(f"the endpoint answered HTTP {response.status_code}: {response.text[:300]}")

    def _post(self, payload: dict[str, Any]) -> Any:
        failure: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            self.requests += 1
            try:
                response = self._sync_client().post(self._url(), json=payload)
            except httpx.TransportError as exc:               # connection errors and timeouts
                failure = exc
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in _RETRY_STATUS and response.status_code < 500:
                    raise self._fail(response)                # the request itself is wrong: retrying cannot help
                failure = self._fail(response)
            if attempt < self.attempts:
                self._sleep(self.backoff_s * 2 ** (attempt - 1))
        raise DecisionError(f"the endpoint failed after {self.attempts} attempts: {failure}")

    async def _apost(self, client: httpx.AsyncClient, payload: dict[str, Any]) -> Any:
        failure: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            self.requests += 1
            try:
                response = await client.post(self._url(), json=payload)
            except httpx.TransportError as exc:
                failure = exc
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in _RETRY_STATUS and response.status_code < 500:
                    raise self._fail(response)
                failure = self._fail(response)
            if attempt < self.attempts:
                await self._asleep(self.backoff_s * 2 ** (attempt - 1))
        raise DecisionError(f"the endpoint failed after {self.attempts} attempts: {failure}")

    def _async_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self._timeout, headers=self._headers, transport=self._transport)

    # ---- pick
    def pick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
             instructions: str = "") -> Pick:
        check_options(options, allow_other)
        payload, back = pick_request(self.endpoint_model, text, options, allow_other, instructions)
        return parse_pick(self._post(payload), back)

    async def apick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
                    instructions: str = "") -> Pick:
        check_options(options, allow_other)
        payload, back = pick_request(self.endpoint_model, text, options, allow_other, instructions)
        async with self._async_client() as client:
            return parse_pick(await self._apost(client, payload), back)

    # ---- score
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        payloads = [score_request(self.endpoint_model, query, t, self.score_instructions) for t in texts]
        with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(payloads))) as pool:
            return [parse_score(r) for r in pool.map(self._post, payloads)]

    async def ascore(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        gate = asyncio.Semaphore(self.max_concurrency)

        async def one(client: httpx.AsyncClient, text: str) -> float:
            async with gate:
                return parse_score(await self._apost(client, score_request(self.endpoint_model, query, text,
                                                                           self.score_instructions)))

        async with self._async_client() as client:
            return list(await asyncio.gather(*[one(client, t) for t in texts]))
