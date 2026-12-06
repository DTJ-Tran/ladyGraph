"""The LadyGraph data model. Terms are defined in CONTEXT.md; see docs/INTERFACE.md §2–3.

The index keeps Concepts, Contexts, addresses and Fingerprints. It never keeps
source text: `Passage.text` exists only in memory while a Document is being
extracted, and Evidence forbids any extra field so a quote can't slip in.
"""
from datetime import datetime
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .address import Address
from .normalize import for_matching, slug

FORMAT = "ladygraph/v1"

Shape = Literal["assemble", "decompose", "map"]


# ---------- actors (OKF §7) ----------

class Actorstamp(BaseModel):
    by: str                         # "human:<id>", "process:<id>" or "<agent>/<version>"
    at: datetime


def is_human(actor: str) -> bool:
    return actor.startswith("human:")


# ---------- ingestion ----------

class Passage(BaseModel):
    address: Address
    text: str                       # as written (rag_chunks.text, never text_norm); never stored in the index
    fingerprint: str                # passage_fingerprint(text)
    section: str = ""               # heading / node_path; guides context choice


class DocVersion(BaseModel):
    file: str                       # e.g. document_versions.version_number + checksum
    metadata: str                   # hash of every metadata field the Document carries
    passages: str                   # hash of passage fingerprints, in order

    def combined(self) -> str:
        return sha256(f"{self.file}|{self.metadata}|{self.passages}".encode()).hexdigest()

    @staticmethod
    def of_passages(fingerprints: list[str]) -> str:
        return sha256("\n".join(fingerprints).encode()).hexdigest()


class Declared(BaseModel):
    """An entry whose meaning a human declared in configuration, so no model is needed to read it.

    The `DeclaredExtractor` turns it into one Concept: `word` is its name, `keywords` become the User words (what
    people type for it) and `facts` go into its description. Nothing here is a passage: the Document's passages still
    carry the text that the evidence points at."""
    word: str                       # the concept's name: a route rule's label, a glossary term
    kind: str = ""                  # the list it came from, in words ("query route rules"); names the context
    type: str = ""                  # the ontology type, when the source says; otherwise the extractor chooses
    keywords: list[str] = []        # aliases, synonyms, markers. A clause may use `&` and `!` (see core/words.py)
    facts: list[str] = []           # the other lines of the entry, as "label: value"
    source: str = "config"          # which source declared it, for the actor stamp of its words


class Document(BaseModel):
    address: Address
    scope: str
    unit: str                       # change unit id
    shape: Shape
    version: DocVersion
    title: str
    passages: list[Passage]
    metadata: dict[str, Any] = {}   # guides context choice: topics, document group, document type
    access_labels: list[str] = []   # carried onto everything derived; never enforced here
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    declared: Declared | None = None    # set when the entry's meaning is declared, so the LLM can be skipped
    rewrite: bool = False               # the entry is a flattened config entry: let the extractor write a reading of it first
    reading: str = ""                   # that reading, a cohesive account of the entry. Context for the extractor, never evidence
    source: str = ""                    # the source that produced it; the actor of words a person wrote into it


# ---------- concepts ----------

class Word(BaseModel):
    text: str
    kind: Literal["document", "user"]
    generated: Actorstamp


class Evidence(BaseModel):
    """One OKF `sources[]` entry: a position and a Fingerprint, never source text."""
    model_config = ConfigDict(extra="forbid")

    id: str                         # footnote key in the body ([^id]); stable across rewrites
    resource: Address               # the passage
    passage: str                    # the passage's Fingerprint; ownership is per passage
    start: int = Field(ge=0)        # characters, in the faithfully normalized passage
    length: int = Field(gt=0)
    fingerprint: str
    unit: str                       # change unit that contributed it
    access_labels: list[str] = []
    stale_after: datetime | None = None   # the document's valid_until


class Relation(BaseModel):
    type: str
    target: str                     # concept id; may not exist yet
    weight: float = 1.0
    evidence_ids: list[str] = []
    unit: str


class Concept(BaseModel):
    id: str                         # permanent, opaque, never reused
    scope: str
    path: str                       # OKF id: /{scope}/{context path}/{slug}; changes on move
    type: str
    context: str                    # context id
    title: str
    words: list[Word] = []
    description: str = ""           # one sentence; the text that gets embedded
    resource: Address | None = None
    body: str = ""                  # LadyGraph's own writing, citing [^evidence-id]
    evidence: list[Evidence] = []
    generated: Actorstamp
    verified: list[Actorstamp] = []
    status: Literal["draft", "stable", "deprecated"] = "stable"
    relations: list[Relation] = []
    merged_into: str | None = None  # set on a Redirect left by a merge
    embedding: list[float] | None = None    # of "{title}. {description}", as a stored document; derived, never exported
    embedding_model: str = ""       # the vector space of `embedding`; search ignores a vector from another model
    extra: dict[str, Any] = {}

    @property
    def access_labels(self) -> set[str]:
        return {label for e in self.evidence for label in e.access_labels}

    def trust_tier(self) -> Literal["unverified", "machine", "human"]:
        if not self.verified:
            return "unverified"
        return "human" if any(is_human(v.by) for v in self.verified) else "machine"


def concept_id(scope: str, context_id: str, founding_word: str) -> str:
    """Opaque and permanent. Derived from fields fixed at founding, so a rebuild
    from the same pinned choices gives the same id."""
    key = f"{scope}|{context_id}|{for_matching(founding_word)}"
    return "cpt_" + sha256(key.encode()).hexdigest()[:12]


def concept_path(scope: str, context_path: list[str], title: str) -> str:
    return "/" + "/".join([scope, *(slug(c) for c in context_path), slug(title)])


# ---------- contexts ----------

class Context(BaseModel):
    id: str                         # permanent, opaque
    scope: str
    parent: str | None = None       # None = top level of the domain; depth is open
    label: str                      # editable; a rename moves the directory, not the id
    description: str = ""
    metadata_seen: dict[str, list[str]] = {}
    embedding: list[float] | None = None
    embedding_model: str = ""
    status: Literal["draft", "stable"] = "draft"
    created_at: datetime            # ties between candidates break on the older context


def context_id(scope: str, parent: str | None, founding_label: str) -> str:
    key = f"{scope}|{parent or ''}|{for_matching(founding_label)}"
    return "ctx_" + sha256(key.encode()).hexdigest()[:12]


class ContextChoice(BaseModel):
    """A pinned context choice; a rebuild replays it instead of asking the LLM."""
    passage_fingerprint: str
    metadata_version: str           # a metadata change re-opens the choice
    word: str
    context: str
    generated: Actorstamp


# ---------- exchange ----------

class Contribution(BaseModel):
    format: Literal["ladygraph/v1"] = FORMAT
    scope: str
    unit: str
    version: DocVersion
    replaces: list[str] | None = None   # passage Fingerprints whose evidence this replaces; None = the whole unit
    access_labels: list[str] = []       # restamped on all of the unit's evidence
    stale_after: datetime | None = None # likewise
    concepts: list[Concept] = []    # each carries only this unit's evidence and relations
    contexts: list[Context] = []
    choices: list[ContextChoice] = []


class Resolution(BaseModel):
    status: Literal["confirmed", "moved", "stale", "unconfirmed"]   # unconfirmed = timed out
    start: int | None = None
    content: str | None = None
