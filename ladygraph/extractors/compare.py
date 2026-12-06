"""Run two extractors on the same Document and say where they differ, without writing anything: the way to see what a flag would change.

Each extractor works on its own copy of the registry, as it does in a real update, and nothing is applied to a store. Concepts are matched by
(title, type), case-insensitively. Placement may differ (a model chooses the topics), so contexts are not compared.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ladygraph.core.model import Concept, Contribution, Document
from ladygraph.core.ontology import Ontology
from ladygraph.core.registry import ContextRegistry


@dataclass
class Comparison:
    document: str
    only_a: list[str] = field(default_factory=list)       # "title [type]" the first extractor made and the second did not
    only_b: list[str] = field(default_factory=list)
    both: list[str] = field(default_factory=list)
    a: Contribution | None = None
    b: Contribution | None = None

    @property
    def agreement(self) -> float:
        """Shared concepts over all concepts either one made; 1.0 when neither made any."""
        total = len(self.only_a) + len(self.only_b) + len(self.both)
        return len(self.both) / total if total else 1.0


def _keys(contribution: Contribution) -> dict[tuple[str, str], Concept]:
    return {(c.title.strip().lower(), c.type): c for c in contribution.concepts}


def compare_extractors(doc: Document, ontology: Ontology, registry: ContextRegistry, a, b) -> Comparison:
    """`a` and `b` are extractors (anything with `extract`); every passage of `doc` is treated as changed."""
    changed = {p.fingerprint for p in doc.passages}
    first = a.extract(doc, changed, ontology, registry.copy(), [], False)
    second = b.extract(doc, changed, ontology, registry.copy(), [], False)
    ka, kb = _keys(first), _keys(second)
    label = lambda keys, src: sorted(f"{src[k].title} [{k[1]}]" for k in keys)
    return Comparison(doc.unit, label(ka.keys() - kb.keys(), ka), label(kb.keys() - ka.keys(), kb), label(ka.keys() & kb.keys(), ka), first, second)
