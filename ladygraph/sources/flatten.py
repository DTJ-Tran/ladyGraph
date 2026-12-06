"""Flatten and normalize unstructured input into Records, the common input of the JSON, pydantic and markdown sources.

Business configuration (routing rules, escalation rules, glossary, skill routing) has no fixed shape. The extractor
needs the same thing from all of it: a title, some metadata, and passages of plain text it can quote. A Flattener is
the step in between:

    raw input (parsed JSON, a pydantic model, markdown files)  --Flattener-->  Records  --FlatSource-->  Documents

A `Record` is one change unit, already normalized. `FlatSource` is the one `Source` implementation that turns Records
into Documents, so versions, validity periods and addresses are computed in one place for every kind of input.

Normalization rules (applied to every value that becomes passage text):
  * text is Unicode NFC and trimmed; numbers and dates become text; booleans become "yes" and "no";
  * empty values (None, "", [], {}) are dropped, so a default that says nothing never reaches the extractor;
  * nested objects become `a.b: value` lines and lists of scalars become `a: x; y; z`;
  * marker clauses written as `a & b & !c` (the host_app routing rule syntax) can be rendered as a sentence.
The output is deterministic: the same input always gives the same text, because the text is fingerprinted and the
Resolver reads it again at search time.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, Field

from ladygraph.core.model import Declared, DocVersion, Document, Passage, Shape
from ladygraph.core.normalize import fingerprint, passage_fingerprint, slug
from ladygraph.core.validity import DEFAULT_TZ, Period, local_midnight, validity_period
from ladygraph.core.validity import next_boundary as _next_boundary

if TYPE_CHECKING:
    from sources.triage import FieldTriage

EPOCH = datetime(1970, 1, 1, tzinfo=DEFAULT_TZ)      # these inputs have no publish date


# ---------- the interface ----------

@dataclass(frozen=True)
class Part:
    """One passage of a Record."""
    anchor: str                  # unique inside the Record; the passage address is <scheme>://<scope>/<unit>#<anchor>
    text: str
    section: str = ""            # guides context choice; the extractor uses it as the label of a new context


@dataclass
class Record:
    """One change unit, flattened. `FlatSource` turns it into a Document."""
    unit: str
    title: str
    parts: list[Part]
    metadata: dict[str, Any] = field(default_factory=dict)
    access_labels: list[str] = field(default_factory=list)
    valid_from: date | None = None
    valid_until: date | None = None
    declared: Declared | None = None              # set when a human declared its meaning: it needs no LLM
    rewrite: bool = False                         # an LLM writes a cohesive reading of the entry before extraction


class Flattener(Protocol):
    def flatten(self, scope: str, raw: Any) -> list[Record]:
        """Turn the raw input for one scope into Records. Units must be unique and stable across runs."""
        ...


# ---------- normalizing values ----------

def clean(value: Any) -> str:
    """A scalar as plain text. Containers are not handled here; see `lines_for`."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return unicodedata.normalize("NFC", str(value)).strip()


def is_blank(value: Any) -> bool:
    if isinstance(value, (list, tuple, dict, set)):
        return all(is_blank(v) for v in (value.values() if isinstance(value, dict) else value))
    return clean(value) == ""


def lines_for(value: Any, label: str) -> list[str]:
    """The default rendering of one field: `label: text` lines, nested keys joined by dots."""
    if is_blank(value):
        return []
    if isinstance(value, dict):
        return [line for k, v in value.items() for line in lines_for(v, f"{label}.{k}" if label else str(k))]
    if isinstance(value, (list, tuple)):
        if all(not isinstance(v, (dict, list, tuple)) for v in value):
            return [f"{label}: " + "; ".join(clean(v) for v in value if not is_blank(v))]
        return [line for i, v in enumerate(value, 1) for line in lines_for(v, f"{label}[{i}]")]
    return [f"{label}: {clean(value)}"]


def describe_markers(clauses: Any) -> str:
    """Marker clauses as a sentence. The clauses are OR-ed; inside one, `&` joins terms that must all appear
    and a leading `!` makes a term forbidden. A clause with no positive term never matches, so it is skipped.

        ["tiếp khách & chi phí & !hội nghị", "quà tặng"]
        -> 'mentions "tiếp khách" and "chi phí" but not "hội nghị"; or mentions "quà tặng"'
    """
    if isinstance(clauses, str):
        clauses = [clauses]
    out = []
    for clause in clauses or []:
        terms = [t.strip() for t in clean(clause).split("&") if t.strip()]
        positive = [t for t in terms if not t.startswith("!") and t]
        negative = [t[1:].strip() for t in terms if t.startswith("!") and t[1:].strip()]
        if not positive:
            continue
        text = "mentions " + " and ".join(f'"{t}"' for t in positive)
        if negative:
            text += " but not " + " or ".join(f'"{t}"' for t in negative)
        out.append(text)
    return "; or ".join(out)


def as_date(value: Any) -> date | None:
    text = clean(value)
    return date.fromisoformat(text[:10]) if text else None


def as_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple)) else [value]
    return [t for t in (clean(v) for v in items) if t]


# ---------- JSON Pointer ----------

def pointer_tokens(pointer: str) -> list[str]:
    if pointer in ("", "/"):
        return []
    if not pointer.startswith("/"):
        raise ValueError(f"a JSON Pointer starts with '/': {pointer!r}")
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def walk(value: Any, tokens: list[str], so_far: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Every (concrete path, value) the pointer reaches. `*` matches every member of an object or list."""
    if not tokens:
        yield so_far, value
        return
    head, rest = tokens[0], tokens[1:]
    if head == "*":
        members = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
        for key, member in members:
            yield from walk(member, rest, (*so_far, str(key)))
    elif isinstance(value, dict) and head in value:
        yield from walk(value[head], rest, (*so_far, head))
    elif isinstance(value, list) and head.isdigit() and int(head) < len(value):
        yield from walk(value[int(head)], rest, (*so_far, head))


# ---------- structured input: rules say what to ingest ----------

class EntryRule(BaseModel):
    """Which part of a structured document to ingest, and how to read it. One rule per kind of business entry."""
    pointer: str                                  # JSON Pointer; `*` picks every member: "/query_route_rules/*"
    kind: str = ""                                # "routing rule"; becomes metadata `kind` and the passage section
    id: str | None = None                         # field that names the entry. Default: its key or position.
                                                  # Left out of the text when `title` is another field
    title: str | None = None                      # field used as the Document title. Default: the id
    where: dict[str, Any] = {}                    # ingest only entries whose fields equal these, e.g. {enabled: true}.
                                                  # An entry that lacks the field is kept
    words: list[str] = []                         # fields that hold what people type for the entry (aliases, markers, synonyms)
    declare: bool = False                         # build one concept from the entry with no LLM: its title, and `words` as User words
    rewrite: bool = False                         # an entry that is not declared: an LLM first writes it as a cohesive reading, which the
                                                  # extractor reads next to the passages. Text in quotation marks becomes User words
    concept_type: str = ""                        # the ontology type of that concept (default: the extractor chooses)
    passage: Literal["field", "entry"] = "field"  # "field": one passage per field, so a quote points at one field.
                                                  # "entry": the whole entry is one passage, which reads like a paragraph
    fields: list[str] | None = None               # only these fields, in this order. Default: all, in file order
    exclude: list[str] = []                       # fields left out of the text
    render: dict[str, Literal["text", "dnf"]] = {}    # field -> renderer. `dnf` reads marker clauses
    labels: dict[str, str] = {}                   # field -> readable label used in the text
    metadata: dict[str, str] = {}                 # metadata key -> field name
    access_labels: list[str] = []                 # fields holding access labels
    valid_from: str | None = None                 # field name
    valid_until: str | None = None                # field name


class EntryFlattener:
    """Flattens parsed JSON (or a dumped pydantic model) by `EntryRule`s. Each matched entry is one Record, and each
    of its fields is one passage, so a quote points at one field."""

    def __init__(self, rules: list[EntryRule], triage: "FieldTriage | None" = None):
        """`triage` judges, for each kind of field, whether it is knowledge. It only sees fields the rule did not
        choose itself: a field named in `fields`, `render`, `labels` or `metadata`, or the title, is always kept."""
        self.rules = rules or [EntryRule(pointer="/*")]
        self.triage = triage

    def flatten(self, scope: str, raw: Any) -> list[Record]:
        records: dict[str, Record] = {}
        for rule in self.rules:
            for path, entry in walk(raw, pointer_tokens(rule.pointer)):
                record = self._record(rule, path, entry)
                if record is None:
                    continue
                unit, n = record.unit, 1
                while unit in records:                # two entries with the same id: keep both, suffix the later one
                    n += 1
                    unit = f"{record.unit}-{n}"
                record.unit = unit
                records[unit] = record
        return list(records.values())

    def _record(self, rule: EntryRule, path: tuple[str, ...], entry: Any) -> Record | None:
        fields = entry if isinstance(entry, dict) else {path[-1] if path else "value": entry}
        if any(k in fields and fields[k] != v for k, v in rule.where.items()):
            return None
        key = path[-1] if path else ""
        entry_id = clean(fields.get(rule.id)) if rule.id else ""
        entry_id = entry_id or key
        title = (clean(fields.get(rule.title)) if rule.title else "") or entry_id or "entry"
        special = {f for f in (rule.valid_from, rule.valid_until, *rule.access_labels) if f}
        if rule.id and rule.title and rule.title != rule.id:      # a slug next to a readable title is noise; when the
            special.add(rule.id)                                  # id is the title (a glossary term), it must stay quotable
        names = rule.fields if rule.fields is not None else list(fields)
        chosen = {*(rule.fields or []), *rule.render, *rule.labels, *rule.metadata.values(),
                  *([rule.title] if rule.title else []), *([rule.id] if rule.id and not rule.title else [])}
        parts: list[Part] = []
        keywords: list[str] = []
        facts: list[str] = []
        for name in names:
            if name in special or name in rule.exclude or name not in fields:
                continue
            if (self.triage is not None and name not in chosen and not is_blank(fields[name])
                    and not self.triage.keep(rule.kind or rule.pointer, name, fields[name])):
                continue
            text = self._render(rule, name, fields[name])
            if text:
                parts.append(Part(anchor=slug(name), text=text, section=rule.kind))
                if name in rule.words:
                    keywords += as_list(fields[name])
                elif name != rule.title:
                    facts.append(text)
        if not parts:
            return None
        if rule.passage == "entry":
            parts = [Part(anchor="entry", text="\n".join(p.text for p in parts), section=rule.kind)]
        metadata = {k: fields.get(f) for k, f in rule.metadata.items() if not is_blank(fields.get(f))}
        if rule.kind:
            metadata = {"kind": rule.kind, **metadata}
        prefix = ".".join(path[:-1])
        unit = f"{prefix}~{slug(entry_id)}" if prefix else slug(entry_id)
        declared = (Declared(word=title, kind=rule.kind, type=rule.concept_type, keywords=list(dict.fromkeys(keywords)),
                             facts=facts) if rule.declare and keywords else None)
        return Record(
            unit=unit, title=title, parts=_unique_anchors(parts), metadata=metadata, declared=declared,
            access_labels=[label for f in rule.access_labels for label in as_list(fields.get(f))],
            valid_from=as_date(fields.get(rule.valid_from)) if rule.valid_from else None,
            valid_until=as_date(fields.get(rule.valid_until)) if rule.valid_until else None,
            rewrite=rule.rewrite and declared is None,
        )

    @staticmethod
    def _render(rule: EntryRule, name: str, value: Any) -> str:
        label = rule.labels.get(name, name)
        if rule.render.get(name) == "dnf":
            sentence = describe_markers(value)
            return f"{label}: {sentence}" if sentence else ""
        return "\n".join(lines_for(value, label))


def _unique_anchors(parts: list[Part]) -> list[Part]:
    seen: dict[str, int] = {}
    out = []
    for p in parts:
        seen[p.anchor] = seen.get(p.anchor, 0) + 1
        anchor = p.anchor if seen[p.anchor] == 1 else f"{p.anchor}-{seen[p.anchor]}"
        out.append(Part(anchor, p.text, p.section))
    return out


# ---------- Records to Documents ----------

class FlatSource:
    """A `Source` over Records. `load(scope)` returns the raw input and `flattener` turns it into Records.

    Every call reads the input again, so `manifest` and `read` always agree with what is on disk now.
    A source built with `scope="finance"` serves only that scope and returns nothing for the others.
    """

    def __init__(self, *, name: str, scheme: str, shape: Shape, load: Callable[[str], Any], flattener: Flattener,
                 document_scheme: str | None = None, scope: str | None = None):
        self.name = name
        self.scheme = scheme
        self.shape = shape
        self.document_scheme = document_scheme
        self.fixed_scope = scope
        self._load = load
        self._flattener = flattener

    # --- Source protocol ---

    def manifest(self, scope: str, now: datetime) -> dict[str, DocVersion]:
        return {u: self._version(r) for u, r in self._records(scope).items() if self._period(r).contains(now)}

    def read(self, scope: str, unit: str) -> Document:
        record = self._records(scope).get(unit)
        if record is None:
            raise KeyError(f"{self.name}: no document {unit!r} in scope {scope!r}")
        return Document(
            address=f"{self.document_scheme or self.scheme}://{scope}/{unit}",
            scope=scope,
            unit=unit,
            shape=self.shape,
            version=self._version(record),
            title=record.title,
            passages=[Passage(address=f"{self.scheme}://{scope}/{unit}#{p.anchor}", text=p.text,
                              fingerprint=passage_fingerprint(p.text), section=p.section) for p in record.parts],
            metadata=dict(record.metadata),
            access_labels=list(record.access_labels),
            valid_from=local_midnight(record.valid_from) if record.valid_from else None,
            valid_until=self._period(record).end,
            declared=record.declared.model_copy(update={"source": self.name}) if record.declared else None,
            rewrite=record.rewrite, source=self.name,
        )

    def next_boundary(self, scope: str, now: datetime) -> datetime | None:
        return _next_boundary([self._period(r) for r in self._records(scope).values()], now)

    # --- internals ---

    def _records(self, scope: str) -> dict[str, Record]:
        if self.fixed_scope is not None and scope != self.fixed_scope:
            return {}
        return {r.unit: r for r in self._flattener.flatten(scope, self._load(scope))}

    @staticmethod
    def _period(record: Record) -> Period:
        return validity_period(EPOCH, record.valid_from, record.valid_until, [])

    @staticmethod
    def _version(record: Record) -> DocVersion:
        """`file` is the content (title, anchors and text), so any edit replaces the unit. `metadata` holds what only
        guides context choice, so a change there re-opens context choices without re-extracting."""
        fingerprints = [passage_fingerprint(p.text) for p in record.parts]
        content = "\x1f".join([record.title, *(f"{p.anchor}={fp}" for p, fp in zip(record.parts, fingerprints))])
        guided = {"metadata": record.metadata, "access": record.access_labels,
                  "from": record.valid_from, "until": record.valid_until,
                  "declared": record.declared.model_dump() if record.declared else None}
        if record.rewrite:                                    # only when on, so turning it on reopens the unit and old hashes stay
            guided["rewrite"] = True
        guide = json.dumps(guided, sort_keys=True, default=str, ensure_ascii=False)
        return DocVersion(file=fingerprint(content), metadata=fingerprint(guide),
                          passages=DocVersion.of_passages(fingerprints))
