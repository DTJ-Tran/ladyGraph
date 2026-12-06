"""The span-tagger interface. Nothing here imports a model or an SDK."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


DEFAULT_GLINER_CHECKPOINT = "gliner-community/gliner_small-v2.5"      # the English GLiNER checkpoint the converted model came from


class NerError(Exception):
    """The call cannot be answered: too many labels for the model, a model error, a bad input."""


@dataclass(frozen=True)
class Span:
    start: int           # character offsets into the text as it was passed, `text == source[start:end]`
    end: int
    text: str
    label: str
    score: float         # 0 to 1, the model's confidence

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"a span needs 0 <= start < end, got {self.start}, {self.end}")


class SpanTagger(Protocol):
    """Finds labelled spans in text, with no generation.

    `labels_per_call`: how many labels one call can carry (a model with fixed label slots), or None for no limit. A caller with more labels
    uses `recognize_all`. Offsets refer to the text exactly as passed: to use them as ladyGraph evidence, pass the passage text after
    `faithful()` (core/normalize.py), the coordinate system evidence positions are in.
    """
    labels_per_call: int | None

    def recognize(self, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]:
        """One list of spans per text, or None for a text the model cannot take (for example, longer than its fixed input).
        `threshold`: the lowest score kept. `flat`: no two spans overlap; False allows nested spans (a name inside a longer name)."""
        ...

    async def arecognize(self, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]: ...
