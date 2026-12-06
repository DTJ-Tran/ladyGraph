"""The interface the index depends on to make small decisions, and the types around it.

Two questions are enough for the whole index:

    pick   Which one of these options does this text belong to, or none of them?
           Used to place a concept in a context (build time) and to choose the next context (search time).
    score  How well does each of these texts answer this query?
           Used to rank the candidates that the descent found.

Options are passed on every call, because the contexts under a node change as the tree grows. An adapter decides
how to realize that: DecisionLite turns an option set into a config entry and reloads when the set is new, an
LLM judge puts the options into a prompt, an HTTP endpoint sends them as JSON. Callers never see the difference.

Text and option descriptions are English. Translating is the caller's job (`llm.translate.Translator`). An adapter
whose model reads Vietnamese well may accept it, but nothing in the index relies on that.

Nothing here imports a model or an SDK, so `core/` and the index can depend on this file alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

OTHER = "__other__"
"""The key of the 'none of the options' answer inside `Pick.probabilities`."""


class DecisionError(Exception):
    """The call failed (model error, timeout, bad answer) after the adapter's own retries."""


@dataclass(frozen=True)
class Option:
    key: str                    # what the caller gets back; stable, for example a context id
    description: str            # English text the model reads; for a context, its summary
    label: str | None = None    # a short readable name (for a context, its label). Models that read option
                                # names use it instead of the opaque key; adapters that do not need it ignore it


@dataclass(frozen=True)
class Pick:
    """The outcome of `pick`.

    `key` is the winning option, or None when no option fits (the 'Other' answer, only possible when
    `allow_other` was true). `probabilities` has one entry per option key, plus `OTHER` when it was allowed.
    The values are non-negative and sum to about 1; an adapter normalizes them if its model does not.
    """
    key: str | None
    probabilities: dict[str, float]
    confidence: float = 0.0     # the model's own confidence in `key`, 0 when it reports none

    def __post_init__(self) -> None:
        if self.key is not None and self.key not in self.probabilities:
            raise ValueError(f"key {self.key!r} is not in probabilities")
        if any(p < 0 for p in self.probabilities.values()):
            raise ValueError("probabilities must not be negative")

    @property
    def uncertain(self) -> bool:
        return self.key is None

    def ranked(self, n: int | None = None) -> list[str]:
        """Option keys, best first, without `OTHER`. Ties keep the option order of `probabilities`."""
        keys = [k for k in self.probabilities if k != OTHER]
        keys.sort(key=lambda k: -self.probabilities[k])      # sort is stable
        return keys if n is None else keys[:n]


def check_options(options: Sequence[Option], allow_other: bool = True) -> None:
    """Reject a bad option set. Every adapter calls this first, so mistakes surface the same way everywhere."""
    if not options:
        raise ValueError("pick needs at least one option")
    keys = [o.key for o in options]
    if len(set(keys)) != len(keys):
        raise ValueError(f"option keys must be unique: {keys}")
    if OTHER in keys:
        raise ValueError(f"{OTHER!r} is reserved for the 'none of the options' answer")
    if any(not o.key or not o.description.strip() for o in options):
        raise ValueError("every option needs a key and a description")


@dataclass(frozen=True)
class PickSpec:
    """A `pick` question without its text: the options, whether 'none' is allowed, and the instructions.

    Frozen and hashable, so it can be used as a dictionary key and compared. An adapter that must set up
    each question ahead of time (DecisionLite) receives the specs through `Preparable.prepare`.
    """
    options: tuple[Option, ...]
    allow_other: bool = True
    instructions: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", tuple(self.options))
        check_options(self.options, self.allow_other)


@runtime_checkable
class Preparable(Protocol):
    """Optional: a decider that is cheaper when it learns its option sets before the first `pick`.

    The index calls `prepare` once per batch (for example after a tree update) when the decider supports it.
    A decider that does not need it simply has no such method.
    """

    def prepare(self, specs: Sequence[PickSpec]) -> None: ...


@runtime_checkable
class Decider(Protocol):
    """Small decisions over English text. Sync and async, like `llm.LlmClient`."""
    model: str                  # provenance: recorded in `generated.by` and in traces

    async def apick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
                    instructions: str = "") -> Pick: ...

    def pick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
             instructions: str = "") -> Pick: ...

    async def ascore(self, query: str, texts: Sequence[str]) -> list[float]: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One number in [0, 1] per text, higher meaning a better answer to `query`.

        Only the order within one call is guaranteed to mean something. Models calibrate differently, so a
        caller must not compare scores from different calls or different adapters.
        """
        ...
