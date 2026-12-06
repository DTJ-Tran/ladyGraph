"""The ontology: the concept types and relation types a system allows.

It answers three questions so nothing else reads the YAML: is this type known,
is this relation allowed, and what should the LLM extractor be told. Contexts
are not declared here; they live in the Context registry.
"""
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class TypeSpec(BaseModel):
    description: str = ""


class RelationSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    description: str = ""
    from_: list[str] = Field(default_factory=list, alias="from")   # empty = any type
    to: list[str] = Field(default_factory=list)                    # empty = any type
    requires_actor: Literal["human", "process"] | None = None      # AMENDS: human (invariant 7)
    origin: str = ""                                               # documentation only
    traverse: bool = True                                          # False = stored, never followed
    weight: float = 1.0
    max_targets: int | None = Field(default=None, ge=1)   # per source concept; None = many
    max_sources: int | None = Field(default=None, ge=1)   # per target concept; None = many
    limit_hint: str = ""                                  # plain-language limit for the extractor; overrides the generated one
    # (None, None) = N:M, (1, None) = N:1, (None, 1) = 1:N, (1, 1) = 1:1


    @property
    def cardinality(self) -> str:
        """source:target, e.g. N:1 when each source has at most one target."""
        return f"{'1' if self.max_sources == 1 else 'N'}:{'1' if self.max_targets == 1 else 'M'}"


class RelationCheck(str, Enum):
    OK = "ok"
    UNDECLARED = "undeclared"       # kept as an untyped link (INTERFACE §4)
    VIOLATION = "violation"         # rejected


class Ontology(BaseModel):
    types: dict[str, TypeSpec] = {}
    relations: dict[str, RelationSpec] = {}

    @classmethod
    def load(cls, path: Path) -> "Ontology":
        return cls.from_yaml(path.read_text(encoding="utf-8"))

    @classmethod
    def from_yaml(cls, text: str) -> "Ontology":
        return cls.model_validate(yaml.safe_load(text) or {})

    def fingerprint(self) -> str:
        """Stored in the manifest. A change re-runs validation, not extraction."""
        return sha256(self.model_dump_json(by_alias=True).encode()).hexdigest()[:16]

    def is_known_type(self, type_: str) -> bool:
        return type_ in self.types

    def check_relation(self, rel_type: str, src_type: str, dst_type: str | None,
                       actor: str) -> tuple[RelationCheck, str]:
        """`dst_type` is None while the target doesn't exist yet; its constraint
        is checked again when the target appears."""
        spec = self.relations.get(rel_type)
        if spec is None:
            return RelationCheck.UNDECLARED, f"{rel_type} is not declared"
        if spec.from_ and src_type not in spec.from_:
            return RelationCheck.VIOLATION, f"{rel_type} cannot start at {src_type}"
        if dst_type is not None and spec.to and dst_type not in spec.to:
            return RelationCheck.VIOLATION, f"{rel_type} cannot end at {dst_type}"
        if spec.requires_actor and not actor.startswith(f"{spec.requires_actor}:"):
            return RelationCheck.VIOLATION, (
                f"{rel_type} requires a {spec.requires_actor}: actor, got {actor}")
        return RelationCheck.OK, ""

    def check_cardinality(self, rel_type: str, targets_of_src: int,
                          sources_of_dst: int) -> tuple[RelationCheck, str]:
        """Counts include the relation being checked. Undeclared types are unlimited."""
        spec = self.relations.get(rel_type)
        if spec is None:
            return RelationCheck.OK, ""
        if spec.max_targets is not None and targets_of_src > spec.max_targets:
            return RelationCheck.VIOLATION, (
                f"{rel_type} allows at most {spec.max_targets} target(s) per source")
        if spec.max_sources is not None and sources_of_dst > spec.max_sources:
            return RelationCheck.VIOLATION, (
                f"{rel_type} allows at most {spec.max_sources} source(s) per target")
        return RelationCheck.OK, ""

    def traversable(self, requested: list[str] | None) -> list[str]:
        """Declared types with traverse=True; undeclared types only when named."""
        if requested is None:
            return [r for r, s in self.relations.items() if s.traverse]
        return [r for r in requested if r not in self.relations or self.relations[r].traverse]

    def extractor_brief(self) -> str:
        """The types and relations the LLM extractor may emit. Relations that
        require a human actor are left out, so the LLM never produces them."""
        lines = ["# Concept types"]
        lines += [f"- `{t}`: {s.description}" for t, s in self.types.items()]
        lines += ["", "# Relation types"]
        for r, s in self.relations.items():
            if s.requires_actor == "human":
                continue
            src = ", ".join(s.from_) or "any"
            dst = ", ".join(s.to) or "any"
            limits = []
            if s.limit_hint:
                limits.append(s.limit_hint.rstrip("."))
            else:
                if s.max_targets is not None:
                    limits.append(f"each {src} source has at most {s.max_targets} target")
                if s.max_sources is not None:
                    limits.append(f"each {dst} target has at most {s.max_sources} source")
            note = f" Cardinality {s.cardinality}" + (f": {'; '.join(limits)}." if limits else ".")
            lines.append(f"- `{r}` ({src} → {dst}): {s.description}{note}")
        return "\n".join(lines)
