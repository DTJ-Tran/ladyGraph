"""Entity kinds from the ingestion config: codes, abbreviations, or any thing a deployment wants to name and explain.

A source yields Documents. Some of what is in them is not prose to interpret but a thing with a name and a meaning
that is written down somewhere: the document code `QĐ.AA.007` stands for a document with a title, the form
`MB02 / QĐ.AA.007` is a form of that document, `KTNB` stands for a phrase. What such a thing looks like, how it is
told apart from its look-alikes, where its meaning is written, and what a good meaning is: those are facts about one
deployment's documents, so they live in the config, next to `sources:`, and no code knows them.

    entities:
      order: [form_code, document_code]            # the kind that owns a piece of text first; a composite kind goes first
      kinds:
        document_code:
          answer: title                            # what it stands for: a title, or an expansion
          pattern: '(?P<doc>[A-ZĐ]{1,3}[.\\-][A-ZĐ]{2,3}[.\\-]\\d{3})'
          key: [doc]                               # the named groups that identify it
          resolvers:                               # where its meaning is written, tried in this order
            - {type: metadata, code: policy_code}  # a Document field holds the code, the Document title is the answer
            - {type: text, pattern: '(?P<title>[^.;\\n]{10,160}?)\\s*\\(Mã số:\\s*{self}\\)'}

    {self} is the kind's own pattern and {other_kind} another kind's pattern, so a form code can be built from a
    document code. The `order` decides who owns a piece of text and every resolver follows it, so the document code
    inside "MB02 / QĐ.AA.007" is read as part of the form and never as a document of its own.

Two keys never merge: `MB02` of one document and `MB02` of another are different forms, because the key is the form
and its document together. Keys fold case, accents and separators the way the keyword matcher does, so `QD.CC.010`,
`QĐ.CC.010` and `PL01 B` / `PL01B` are one each.

Resolver types: `metadata` (a Document field holds the code), `title` (the code is inside the Document title), `text`
(a regex over passages, with a named group `title`), `paren_initials` (the words in front of "(ABBR)" must spell it).
`check: initials` accepts a text answer only if the initials of its words spell the key. `tier` labels the confidence,
and `in_sections` limits a text resolver to passages whose section matches (a "Từ viết tắt" list is a definition).

Run it on any configured source:

    PYTHONPATH=. python -m sources.entities --config <ladygraph.yaml> --scope <scope> [--kind <name>] [--unresolved]
"""
from __future__ import annotations

import argparse
import collections
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ladygraph.core.model import Document
from ladygraph.core.normalize import faithful, fingerprint, for_matching
from ladygraph.core.validity import DEFAULT_TZ

SKIP_WORDS = ["cua", "va", "doi", "voi", "cho", "tai", "tu", "den", "la", "the", "of", "for", "and", "hoac"]
MAX_POINTERS = 20


def fold(text: str) -> str:
    """The key form of a text: lowercase, no accents, no separators. The same folding the keyword matcher uses."""
    return re.sub(r"[^a-z0-9]", "", for_matching(text).replace(" ", ""))


# ---------- config ----------

class TitleRules(BaseModel):
    """What a good answer looks like. A title never holds a table-cell separator, whatever the config says."""
    strip: list[Literal["numbers", "extension", "kinds"]] = []    # drop table-cell numbers, a file extension, any code found inside
    min_words: int = 1                                            # words of 3+ letters for a title, any word for an expansion
    reject: list[str] = []                                        # regexes (case-insensitive) that disqualify an answer


class Resolver(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["metadata", "title", "text", "paren_initials"]
    code: str | None = None                  # metadata: the Document.metadata key that holds the code
    pattern: str | None = None               # text: a regex with a named group `title`; {self} and {kind} are expanded
    check: Literal["initials"] | None = None
    tier: str = ""
    in_sections: str | None = None           # text: only passages whose section matches this regex
    skip_title_matching: str | None = None   # title: ignore Document titles that match (an appendix file is not its parent)
    skip_words: list[str] = SKIP_WORDS       # initials: small words the full form may leave out

    @model_validator(mode="after")
    def _complete(self) -> "Resolver":
        if self.type == "metadata" and not self.code:
            raise ValueError("a metadata resolver needs `code`: the Document.metadata key that holds the code")
        if self.type == "text" and not self.pattern:
            raise ValueError("a text resolver needs `pattern`")
        return self


class Classes(BaseModel):
    """A label for an entry, read from the start of one key group: QT is a process, QĐ a regulation."""
    model_config = ConfigDict(populate_by_name=True)

    from_: str = Field(alias="from")
    by_prefix: dict[str, str]


class ConceptRules(BaseModel):
    """Which lexicon entries become concepts, how they read, and which links to document concepts are kept.

    Measured on the local example_kb (docs/PROGRESS.md): without the guards below, 70 concepts of which 53 had no meaning
    (ordinary words in capitals such as NAM and CHI) and links that only joined neighbours in a long passage; with them,
    23 concepts and half the links, and nothing got worse. The numbers were tuned on one corpus: check them on yours."""
    model_config = ConfigDict(extra="forbid")

    type: str = "term"                       # the ontology type of these concepts
    relation: str = "REFERS_TO"              # a document concept refers to a code that its passage mentions
    actor: str = "entities-config"           # who wrote the patterns: a code's user word is stamped human:<actor>
    describe_resolved: str = "{meaning} ({code})."
    describe_unresolved: str = "{code}, no full name is written in the loaded documents."
    # which entries get a concept
    max_share: float = Field(0.08, gt=0, le=1)     # in more than this share of passages: a hub that links everything to nothing
    min_passages_unresolved: int = 3               # an entry with no meaning needs this many passages
    lowercase_words: int = 3                       # an expansion with no meaning that is also written normally this often is a word
    # evidence and links
    evidence_per_document: int = 3                 # mentions kept per document, the written meaning first
    max_links: int = 4                             # links per document concept
    heading_chars: int = 120                       # a concept whose evidence starts this early in its passage is the passage's heading
    max_codes_in_passage: int = 4                  # and the passage may mention at most this many codes

    @field_validator("describe_resolved", "describe_unresolved")
    @classmethod
    def _template(cls, template: str) -> str:
        try:
            template.format(code="", meaning="", count=0)
        except (KeyError, IndexError, ValueError) as error:
            raise ValueError(f"a description may use only {{code}}, {{meaning}} and {{count}} ({error})") from error
        return template


class EntityKind(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: Literal["title", "expansion"]
    pattern: str
    key: list[str]
    label: str = ""                          # what the entries are called, the label of their context (default: the kind name)
    concept: bool = True                     # false: entries of this kind never become concepts
    classes: Classes | None = None
    title: TitleRules = Field(default_factory=TitleRules)
    resolvers: list[Resolver] = []


class EntityConfig(BaseModel):
    order: list[str]
    kinds: dict[str, EntityKind]
    concepts: ConceptRules | None = None     # present: entries become concepts (extractors/lexicon.py)

    @field_validator("kinds")
    @classmethod
    def _named(cls, kinds: dict[str, EntityKind]) -> dict[str, EntityKind]:
        for name in kinds:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError(f"kind name {name!r} must be lowercase letters, digits and underscores")
        return kinds

    @model_validator(mode="after")
    def _consistent(self) -> "EntityConfig":
        if sorted(self.order) != sorted(self.kinds):
            raise ValueError(f"`order` must list every kind exactly once: order {self.order}, kinds {sorted(self.kinds)}")
        patterns = expanded_patterns(self.kinds)                           # raises on an unknown kind, a cycle or a bad regex
        for name, kind in self.kinds.items():
            groups = set(re.compile(patterns[name]).groupindex)
            missing = [g for g in kind.key if g not in groups]
            if missing:
                raise ValueError(f"kind {name}: key group(s) {missing} are not named groups of its pattern")
            for rx in kind.title.reject:
                _compile(rx, f"kind {name}: title.reject")
            for i, r in enumerate(kind.resolvers, 1):
                where = f"kind {name}, resolver {i}"
                for label, rx in (("in_sections", r.in_sections), ("skip_title_matching", r.skip_title_matching)):
                    if rx:
                        _compile(rx, f"{where}: {label}")
                if r.type == "text":
                    compiled = _compile(expand(r.pattern, name, patterns), f"{where}: pattern")
                    if "title" not in compiled.groupindex:
                        raise ValueError(f"{where}: a text pattern needs a named group `title` for the answer")
                    absent = [g for g in kind.key if g not in compiled.groupindex]
                    if absent:
                        raise ValueError(f"{where}: the pattern must contain {{self}} so the key group(s) {absent} are found")
                if r.type == "paren_initials" and kind.answer != "expansion":
                    raise ValueError(f"{where}: paren_initials gives an expansion, but this kind's answer is {kind.answer}")
            if kind.classes and kind.classes.from_ not in kind.key:
                raise ValueError(f"kind {name}: classes.from must be one of its key groups")
        return self


def _compile(rx: str, where: str) -> re.Pattern:
    try:
        return re.compile(rx)
    except re.error as error:
        raise ValueError(f"{where}: not a valid regex ({error})") from error


def expanded_patterns(kinds: dict[str, EntityKind]) -> dict[str, str]:
    """Each kind's pattern with {other_kind} replaced by that kind's own pattern, by dependency and not by priority."""
    done: dict[str, str] = {}
    visiting: list[str] = []

    def pattern_of(name: str) -> str:
        if name in done:
            return done[name]
        if name in visiting:
            raise ValueError(f"kinds refer to each other in a loop: {' -> '.join([*visiting, name])}")
        visiting.append(name)
        p = kinds[name].pattern
        for other in kinds:
            if "{" + other + "}" in p:
                p = p.replace("{" + other + "}", f"(?:{pattern_of(other)})")
        for token in re.findall(r"\{([a-z][a-z0-9_]*)\}", p):
            raise ValueError(f"kind {name}: {{{token}}} is not a kind (the kinds are {sorted(kinds)})")
        visiting.pop()
        done[name] = p
        _compile(p, f"kind {name}: pattern")
        return p

    return {name: pattern_of(name) for name in kinds}


def expand(template: str, own: str, patterns: dict[str, str]) -> str:
    out = template.replace("{self}", f"(?:{patterns[own]})")
    for name, p in patterns.items():
        out = out.replace("{" + name + "}", f"(?:{p})")
    return out


def load_entities(path: Path | str) -> EntityConfig | None:
    """The `entities:` section of ladygraph.yaml, or None when it has none."""
    with open(path, encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("entities")
    return EntityConfig.model_validate(section) if section else None


# ---------- the lexicon ----------

@dataclass(frozen=True)
class Pointer:
    """Where something was found. Never text: an address, and for a passage a span and the fingerprint of its words."""
    document: str
    passage: str = ""
    start: int = -1
    length: int = 0
    fingerprint: str = ""


@dataclass
class Answer:
    text: str
    resolver: str                            # "<kind>:<n>:<type>", so the config order is visible in the report
    tier: str
    at: Pointer


@dataclass
class Entry:
    kind: str
    key: tuple[str, ...]
    display: str                             # the first spelling seen
    label: str = ""                          # from `classes`
    passages: int = 0
    documents: set[str] = field(default_factory=set)
    answers: list[Answer] = field(default_factory=list)
    mentions: list[Pointer] = field(default_factory=list)
    code: str = ""                           # the key groups as first written, "PL01B / QĐ.AA.007": what a concept is titled

    def best(self) -> Answer | None:
        """The answer of the first resolver, in config order, that gave one. Within it, the most frequent wording."""
        if not self.answers:
            return None
        first = min(self.answers, key=lambda a: int(a.resolver.split(":")[1]))
        same = [a for a in self.answers if a.resolver == first.resolver]
        wording = collections.Counter(fold(a.text) for a in same).most_common(1)[0][0]
        return next(a for a in same if fold(a.text) == wording)

    def agree(self) -> bool:
        """Two or more resolvers answered and their wordings start the same."""
        by_resolver = {a.resolver: fold(a.text)[:25] for a in self.answers}
        return len(by_resolver) >= 2 and len(set(by_resolver.values())) == 1


class Lexicon:
    def __init__(self, entries: dict[tuple[str, ...], Entry], *, passages: int = 0,
                 lowercase: collections.Counter | None = None, expansions: frozenset[str] = frozenset()):
        self.entries = entries
        self.passages = passages                                            # passages read, for the hub test
        self.lowercase = lowercase or collections.Counter()                 # folded word -> times written in normal (not all-caps) form
        self.expansions = expansions                                        # the kinds whose answer is an expansion

    def eligible(self, entry: Entry, rules: ConceptRules) -> bool:
        """Does this entry deserve a concept? Not a hub, and when no meaning was found, not a word in capitals."""
        if self.passages and entry.passages / self.passages > rules.max_share:
            return False
        if entry.best() is None:
            if entry.passages < rules.min_passages_unresolved:
                return False
            if entry.kind in self.expansions and self.lowercase[entry.key[-1]] >= rules.lowercase_words:
                return False
        return True

    def of(self, kind: str) -> list[Entry]:
        return [e for e in self.entries.values() if e.kind == kind]

    def get(self, kind: str, *key_parts: str) -> Entry | None:
        return self.entries.get((kind, *(fold(p) for p in key_parts)))

    def unresolved(self, kind: str, min_passages: int = 1) -> list[Entry]:
        return sorted((e for e in self.of(kind) if e.best() is None and e.passages >= min_passages),
                      key=lambda e: -e.passages)


# ---------- the engine ----------

class EntityEngine:
    def __init__(self, config: EntityConfig):
        self.config = config
        self.kinds = config.kinds
        self.patterns = expanded_patterns(self.kinds)
        self.compiled = {name: re.compile(p) for name, p in self.patterns.items()}

    # --- finding things: the one place that decides which kind owns which text ---

    def claimed(self, text: str) -> list[tuple[str, re.Match]]:
        taken: list[tuple[int, int]] = []
        out: list[tuple[str, re.Match]] = []
        for kind in self.config.order:
            for m in self.compiled[kind].finditer(text):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                out.append((kind, m))
        return out

    def key_of(self, kind: str, m: re.Match) -> tuple[str, ...]:
        return (kind, *(fold(m.group(g) or "") for g in self.kinds[kind].key))

    def mentions(self, doc: Document, passage) -> list[tuple[tuple[str, ...], Pointer]]:
        """Every thing found in one passage, as its key and where it is. A span that cannot be placed is left out."""
        found = []
        for kind, m in self.claimed(passage.text):
            pointer = self._pointer(doc, passage, m)
            if pointer.start >= 0:
                found.append((self.key_of(kind, m), pointer))
        return found

    def label_of(self, kind: str) -> str:
        return self.kinds[kind].label or kind.replace("_", " ").capitalize()

    # --- building ---

    def build(self, documents: Iterable[Document]) -> Lexicon:
        entries: dict[tuple[str, ...], Entry] = {}
        docs = list(documents)

        def entry_for(kind: str, m: re.Match) -> Entry:
            key = self.key_of(kind, m)
            if key not in entries:
                code = " / ".join((m.group(g) or "").strip() for g in self.kinds[kind].key)
                entries[key] = Entry(kind, key, m.group(0).strip(), label=self._label(kind, m), code=code)
            return entries[key]

        lowercase: collections.Counter = collections.Counter()
        for doc in docs:                                                   # 1. every mention
            for passage in doc.passages:
                for word in re.findall(r"[^\W\d_]{2,8}", passage.text):
                    if word != word.upper():
                        lowercase[fold(word)] += 1
                seen: set[tuple[str, ...]] = set()
                for kind, m in self.claimed(passage.text):
                    e = entry_for(kind, m)
                    e.documents.add(doc.unit)
                    if e.key not in seen:
                        seen.add(e.key)
                        e.passages += 1
                    if len(e.mentions) < MAX_POINTERS:
                        e.mentions.append(self._pointer(doc, passage, m))
        for kind in self.config.order:                                     # 2. every resolver, in the config's order
            for number, resolver in enumerate(self.kinds[kind].resolvers, 1):
                label = f"{kind}:{number}:{resolver.type}"
                for doc in docs:
                    self._apply(resolver, label, kind, doc, entries, entry_for)
        return Lexicon(entries, passages=sum(len(d.passages) for d in docs), lowercase=lowercase,
                       expansions=frozenset(k for k, v in self.kinds.items() if v.answer == "expansion"))

    def _label(self, kind: str, m: re.Match) -> str:
        c = self.kinds[kind].classes
        if not c:
            return ""
        prefix = fold(re.split(r"[.\-/ ]", m.group(c.from_) or "")[0])
        return next((label for p, label in c.by_prefix.items() if fold(p) == prefix), "")

    def _pointer(self, doc: Document, passage, m: re.Match) -> Pointer:
        span = m.group(0)
        approx = len(re.sub(r"\s+", " ", passage.text[:m.start()]))
        ft = faithful(passage.text)
        quote = faithful(span)
        start = ft.find(quote, max(0, approx - 8)) if quote else -1
        return Pointer(doc.address, passage.address, start, len(quote), fingerprint(quote) if start >= 0 else "")

    # --- answers ---

    def _good(self, kind: str, text: str) -> bool:
        rules = self.kinds[kind].title
        if "|" in text:                                                     # a serialized table row is not a title
            return False
        words = re.findall(r"[A-Za-zĐđà-ỹÀ-Ỹ]{3,}", text) if self.kinds[kind].answer == "title" else re.findall(r"\w+", text)
        return len(words) >= rules.min_words and not any(re.search(r, text, re.I) for r in rules.reject)

    def _clean(self, kind: str, text: str) -> str:
        strip = self.kinds[kind].title.strip
        if "kinds" in strip:
            for other in self.config.order:
                if self.kinds[other].answer == "title":
                    text = self.compiled[other].sub(" ", text)
        if "numbers" in strip:
            text = re.sub(r"(?<![\w])[\d:/.\-]+(?![\w])", " ", text)
        if "extension" in strip:
            text = re.sub(r"\.(pdf|docx?|xlsx?)(\.\d+ copy)?\b", "", text, flags=re.I)
            text = re.sub(r"\s+(?:ok|copy)\s*\d*$", "", text, flags=re.I)
        text = re.sub(r"\(\s*\)", " ", text)                                # a code was cut out of its parentheses
        return re.sub(r"\s+", " ", text).strip(" -–|.:/")

    def _give(self, entry: Entry, kind: str, label: str, resolver: Resolver, text: str, at: Pointer) -> None:
        text = self._clean(kind, text)
        if self._good(kind, text):
            entry.answers.append(Answer(text, label, resolver.tier, at))

    def _initials(self, short: str, long: str, skip: list[str]) -> bool:
        if re.fullmatch(r"v\d+(\.\d+)?", short.lower()):                    # a version is not an abbreviation
            return False
        words = [fold(w) for w in long.split() if fold(w)]
        target = fold(short)
        return ("".join(w[0] for w in words) == target
                or "".join(w[0] for w in words if w not in {fold(s) for s in skip}) == target)

    def _apply(self, r: Resolver, label: str, kind: str, doc: Document, entries, entry_for) -> None:
        title_at = Pointer(doc.address)
        if r.type in ("metadata", "title"):
            if r.type == "metadata":
                source = str(doc.metadata.get(r.code) or "")
                found = [m for k, m in self.claimed(source) if k == kind]
                if not found:
                    return
                cut = self._after_codes(doc.title)
                title = doc.title[cut:] if cut else doc.title
            else:
                if r.skip_title_matching and re.match(r.skip_title_matching, doc.title):
                    return
                found = [m for k, m in self.claimed(doc.title) if k == kind]
                if not found:
                    return
                title = self.compiled[kind].sub(" ", doc.title)
            for m in found:
                self._give(entry_for(kind, m), kind, label, r, title, title_at)
        elif r.type == "text":
            rx = re.compile(expand(r.pattern, kind, self.patterns))
            section = re.compile(r.in_sections, re.I) if r.in_sections else None
            for passage in doc.passages:
                if section and not section.search(passage.section or ""):
                    continue
                for m in rx.finditer(passage.text):
                    if r.check == "initials" and not self._initials(m.group(self.kinds[kind].key[0]), m.group("title"), r.skip_words):
                        continue
                    self._give(entry_for(kind, m), kind, label, r, m.group("title"), self._pointer(doc, passage, m))
        elif r.type == "paren_initials":
            rx = re.compile(r"\(\s*" + f"(?:{self.patterns[kind]})" + r"\s*\)")
            for passage in doc.passages:
                for m in rx.finditer(passage.text):
                    word = m.group(self.kinds[kind].key[0])
                    before = re.findall(r"\S+", passage.text[max(0, m.start() - 200):m.start()])
                    for n in range(2, min(len(word) + 6, 9)):
                        candidate = " ".join(before[-n:])
                        if self._initials(word, candidate, r.skip_words):
                            self._give(entry_for(kind, m), kind, label, r, candidate, self._pointer(doc, passage, m))
                            break

    def _after_codes(self, title: str) -> int:
        """Where the last code of a title ends: the words after it are the title proper."""
        ends = [m.end() for k, m in self.claimed(title) if self.kinds[k].answer == "title"]
        return max(ends) if ends else 0


# ---------- the report ----------

def report(lexicon: Lexicon, config: EntityConfig, kind: str | None = None, unresolved: bool = False, frequent: int = 5) -> str:
    lines = [f"{'kind':18} {'distinct':>8} {'resolved':>10} {f'in {frequent}+ passages':>16} {'resolved there':>15}"]
    for name in ([kind] if kind else config.order):
        every = lexicon.of(name)
        often = [e for e in every if e.passages >= frequent]
        ok = [e for e in every if e.best()]
        okf = [e for e in often if e.best()]
        lines.append(f"{name:18} {len(every):>8} {len(ok):>5} ({len(ok) / max(1, len(every)):.0%}) {len(often):>10} {len(okf):>9} ({len(okf) / max(1, len(often)):.0%})")
    if config.concepts is not None:
        counts = {name: sum(config.kinds[name].concept and lexicon.eligible(e, config.concepts) for e in lexicon.of(name))
                  for name in ([kind] if kind else config.order)}
        lines.append("\nas concepts (hubs, and capitalised words with no meaning, left out): " + ", ".join(f"{n} {c}" for n, c in counts.items()))
    for name in ([kind] if kind else config.order):
        shown = sorted((e for e in lexicon.of(name) if e.best()), key=lambda e: -e.passages)[:5]
        if shown:
            lines.append(f"\n{name}: the most mentioned with an answer")
        for e in shown:
            best = e.best()
            lines.append(f"  {' / '.join(part.upper() for part in e.key[1:]):26} x{e.passages:<4} {('[' + e.label + '] ') if e.label else ''}"
                         f"{best.text[:62]!r}  via {best.resolver.split(':', 1)[1]}{' (tier ' + best.tier + ')' if best.tier else ''}")
        if unresolved:
            gap = lexicon.unresolved(name, frequent)[:8]
            if gap:
                lines.append(f"{name}: mentioned in {frequent}+ passages and not explained anywhere: " +
                             ", ".join(f"{e.display} ({e.passages})" for e in gap))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from sources.factory import load_sources

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="a ladygraph.yaml with `sources:` and `entities:`")
    parser.add_argument("--scope", action="append", required=True)
    parser.add_argument("--kind", help="only this kind")
    parser.add_argument("--unresolved", action="store_true", help="also list frequent things no source explains")
    args = parser.parse_args(argv)

    config = load_entities(args.config)
    if config is None:
        raise SystemExit(f"{args.config} has no `entities:` section")
    now = datetime.now(DEFAULT_TZ)
    docs: list[Document] = []
    for name, source in load_sources(args.config).items():
        for scope in args.scope:
            units = source.manifest(scope, now)
            docs += [source.read(scope, unit) for unit in units]
            print(f"{name}/{scope}: {len(units)} documents")
    print(report(EntityEngine(config).build(docs), config, args.kind, args.unresolved))


if __name__ == "__main__":
    main()
