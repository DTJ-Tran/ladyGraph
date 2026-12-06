"""Find the knowledge in any configuration file, with no rules written for it.

`EntryFlattener` needs a rule for each kind of entry (`pointer`, `id`, `title`, ...). That works when you know the file.
`AutoFlattener` needs nothing: it reads the shape of the data and the words of the field names (`sources/signals.py`),
keeps what explains itself, and drops what only the system reads.

How it works, in order:

  1. Entries. Every object that is an item of a list is one entry (a route rule, a glossary term, a metadata field, a
     prompt block). Every other leaf belongs to one `profile` entry that describes the file itself (its title, owner).
  2. Scores. Each leaf gets a score from the kind of value and the field name, with reasons. A leaf that refers to
     another entry, by its id or by a term that entry defines, earns more: it explains why the neighbours are related.
  3. Protected entries (`kind: secret`, `visibility: restricted`) are skipped, or kept with the value as an access label.
  4. Assembled copies are dropped: a long text whose lines all appear in smaller texts (a system prompt built from its
     blocks) is a copy, and so is a text that appears twice.
  5. Doubtful leaves go to a Decider when there is one (`sources/triage.py`), and are dropped when there is not.
     Long text is judged by what it says: domain knowledge, or only an instruction to an assistant.
  6. An entry that keeps nothing but its own label explains nothing and is dropped.
  7. What stays is normalized: `a & b & !c` markers are written as words, and ids that refer to an entry are written as
     its title. An e-mail address or phone number inside a kept entry stays as a context line, because it says who to
     contact; `redact: [email, phone]` masks them for a deployment that must not send them to a model.

See what it decided, and why, on any file, without a model:

    PYTHONPATH=. python -m sources.auto --file <config.json> [--all]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from ladygraph.core.normalize import slug
from ladygraph.core.model import Declared
from ladygraph.sources.flatten import Part, Record, clean
from ladygraph.sources.signals import (ID_KEYS, NAMING_KEYS, REFERS_BY_ID, REFERS_BY_TERM, describe_clause, effective_kind,
                             is_protected, normalized, redact, score_leaf, value_kind)

if TYPE_CHECKING:
    from sources.triage import FieldTriage


class AutoConfig(BaseModel):
    keep_score: int = 2                           # a leaf scoring this or more is kept
    ambiguous_score: int = 1                      # a leaf scoring exactly this goes to the Decider, or is dropped
    passage: Literal["entry", "field"] = "entry"  # "entry": one paragraph per entry. "field": one passage per field
    protected: Literal["skip", "label"] = "skip"  # an entry marked secret or private: leave it out, or keep it with its label
    redact: list[Literal["email", "phone"]] = []   # mask contact details before extraction. Off: they are context for a concept
    judge_prose: bool = True                      # ask the Decider whether long text is knowledge or only an instruction
    judge_min_words: int = 12                     # only text this long is asked about. Names and short phrases never are
    declare: bool = True                          # an entry with a title and keyword lists, and no prose to read, becomes a concept with no LLM
    rewrite: bool = False                         # an entry that goes to the LLM is first written as a cohesive reading (extractors/reading.py)
    types: dict[str, str] = {}                    # ontology type of declared concepts, by kind: {"glossary": "term"}
    knowledge_names: list[str] = []               # extra field-name stems that lean to knowledge
    system_names: list[str] = []                  # extra field-name words that lean to configuration


@dataclass
class Leaf:
    key: str                                      # dotted path inside its entry, such as "metadata_filters.sub_category"
    value: Any
    kind: str = ""
    score: int = 0
    reasons: list[str] = field(default_factory=list)
    verdict: str = "drop"                         # keep | drop
    note: str = ""                                # why, when the score did not decide


@dataclass
class Entry:
    path: tuple[str, ...]
    leaves: list[Leaf] = field(default_factory=list)
    profile: bool = False
    status: str = "ok"                            # ok | protected | bare
    id: str = ""
    title: str = ""
    kind: str = ""                                # the list the entry came from, in words: "query route rules"
    unit: str = ""
    label: str = ""                               # access label, when `protected: label`
    declared_id: str = ""                         # the id the file itself gives, never a position

    @property
    def where(self) -> str:
        return "/".join(self.path) if self.path else "(profile)"


class AutoFlattener:
    def __init__(self, config: AutoConfig | None = None, triage: "FieldTriage | None" = None):
        self.config = config or AutoConfig()
        self.triage = triage

    # ---------- the Flattener interface ----------

    def flatten(self, scope: str, raw: Any) -> list[Record]:
        entries = self.analyse(raw, judge=True)
        records, used = [], set()
        for e in entries:
            if e.status != "ok":
                continue
            kept = [leaf for leaf in e.leaves if leaf.verdict == "keep"]
            lines = {leaf.key: self._render(leaf, entries, self._label(e, leaf, kept)) for leaf in kept}
            lines = {k: v for k, v in lines.items() if v}
            if not lines:
                continue
            parts = ([Part("entry", "\n".join(lines.values()), e.kind)] if self.config.passage == "entry" else
                     [Part(slug(k), text, e.kind) for k, text in lines.items()])
            unit, n = e.unit, 1
            while unit in used:
                n += 1
                unit = f"{e.unit}-{n}"
            used.add(unit)
            declared = self._declared(e, kept, lines) if self.config.declare else None
            records.append(Record(unit=unit, title=redact(e.title, tuple(self.config.redact)), parts=parts,
                                  metadata={"kind": e.kind} if e.kind else {}, access_labels=[e.label] if e.label else [],
                                  declared=declared, rewrite=self.config.rewrite and declared is None))
        return records

    def _declared(self, e: Entry, kept: list[Leaf], lines: dict[str, str]) -> Declared | None:
        """One concept from an entry whose meaning is already stated: a title, and lists of words people use for it.
        An entry with prose to read (a paragraph, an FAQ answer) is left to the LLM."""
        title = next((leaf for leaf in kept if leaf.note == "title"), None)
        vocab = [leaf for leaf in kept if leaf.kind == "vocab" and leaf.note != "title" and isinstance(leaf.value, (list, tuple))]
        if e.profile or title is None or not vocab:
            return None
        if any(leaf.kind == "sentence" and isinstance(leaf.value, str) and leaf.note != "title"
               and len(leaf.value.split()) >= self.config.judge_min_words for leaf in kept):
            return None
        mask = tuple(self.config.redact)
        keywords = list(dict.fromkeys(redact(i, mask) for leaf in vocab for i in self._items(leaf.value)))
        facts = [lines[leaf.key] for leaf in kept if leaf is not title and leaf not in vocab and leaf.key in lines]
        return Declared(word=redact(e.title, mask), kind=e.kind, type=self.config.types.get(e.kind, ""),
                        keywords=keywords, facts=facts)

    # ---------- analysis ----------

    def analyse(self, raw: Any, *, judge: bool) -> list[Entry]:
        entries = self._collect(raw)
        for e in entries:
            self._name(e)
        ids, phrases = self._index(entries)
        known, system = tuple(self.config.knowledge_names), tuple(self.config.system_names)
        for i, e in enumerate(entries):
            for leaf in e.leaves:
                leaf.kind = effective_kind(leaf.key, leaf.value, known, system)
                refers = self._refers(leaf, i, ids, phrases)
                leaf.score, leaf.reasons = score_leaf(leaf.key, leaf.value, refers=refers,
                                                      extra_knowledge=known, extra_system=system)
                leaf.verdict = "keep" if leaf.score >= self.config.keep_score else "drop"
        self._protect(entries)
        self._dedupe(entries)
        for e in entries:
            if e.status == "ok":
                self._judge(e, judge)
                self._require_content(e)
        return entries

    def _collect(self, raw: Any) -> list[Entry]:
        profile = Entry(path=(), profile=True)
        entries: list[Entry] = []

        def visit(node: Any, path: tuple[str, ...], rel: tuple[str, ...], owner: Entry) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    visit(v, (*path, str(k)), (*rel, str(k)), owner)
            elif isinstance(node, list) and any(isinstance(i, dict) for i in node):
                for i, item in enumerate(node):
                    if isinstance(item, dict):
                        entry = Entry(path=(*path, str(i)))
                        entries.append(entry)
                        for k, v in item.items():
                            visit(v, (*path, str(i), str(k)), (str(k),), entry)
                    elif value_kind(item) != "empty":
                        owner.leaves.append(Leaf(".".join(rel), item))
            elif value_kind(node) != "empty":
                owner.leaves.append(Leaf(".".join(rel), node))

        visit(raw, (), (), profile)
        return [profile, *entries]

    @staticmethod
    def _name(e: Entry) -> None:
        """The entry's title, id, kind and unit."""
        def top(leaf: Leaf) -> str:
            return leaf.key.split(".")[-1].lower() if e.profile else leaf.key.lower()

        naming = next((leaf for key in NAMING_KEYS for leaf in e.leaves
                       if top(leaf) == key and (e.profile or "." not in leaf.key)
                       and value_kind(leaf.value) in ("token", "word", "phrase", "sentence")), None)
        ident = next((leaf for key in ID_KEYS for leaf in e.leaves if "." not in leaf.key and leaf.key.lower() == key
                      and value_kind(leaf.value) in ("token", "word", "phrase")), None)
        if naming is None:        # no field is named like a title: the first short text of the entry is its name (a question, a name)
            short = [leaf for leaf in e.leaves if "." not in leaf.key and isinstance(leaf.value, str)
                     and value_kind(leaf.value) in ("word", "phrase", "sentence") and len(leaf.value.split()) <= 12]
            naming = short[0] if short and not e.profile else None
        e.title = clean(naming.value)[:80] if naming else (clean(ident.value) if ident else "")
        e.id = clean(ident.value) if ident else e.title
        e.declared_id = e.id
        if naming:
            naming.note = "title"
        if e.profile:
            e.title, e.kind, e.unit = e.title or "configuration", "domain profile", "profile"
            return
        parent = [p for p in e.path[:-1] if not p.isdigit()]
        e.kind = parent[-1].replace("_", " ") if parent else ""
        e.id = e.id or e.path[-1]
        e.title = e.title or e.id
        e.unit = f"{parent[-1]}~{slug(e.id)}" if parent else slug(e.id)

    @staticmethod
    def _items(value: Any) -> list[str]:
        return [clean(v) for v in (value if isinstance(value, (list, tuple)) else [value]) if value_kind(v) != "empty"]

    def _index(self, entries: list[Entry]) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
        """Which entries define each id and each term, so a leaf can tell when it refers to a neighbour."""
        ids: dict[str, set[int]] = {}
        phrases: dict[str, set[int]] = {}
        for i, e in enumerate(entries):
            if e.profile:
                continue
            if e.declared_id:
                ids.setdefault(normalized(e.declared_id), set()).add(i)
            if e.title and e.title != e.id or e.declared_id:
                phrases.setdefault(normalized(e.title), set()).add(i)
            for leaf in e.leaves:
                if value_kind(leaf.value) == "vocab" and isinstance(leaf.value, (list, tuple)):
                    for item in self._items(leaf.value):
                        phrases.setdefault(normalized(item), set()).add(i)
        return ids, phrases

    def _refers(self, leaf: Leaf, own: int, ids: dict[str, set[int]], phrases: dict[str, set[int]]) -> int:
        """The bonus for pointing at a neighbour: by its id is a link, by a term it defines is a match."""
        if leaf.note == "title" or value_kind(leaf.value) not in ("token", "tokens", "word", "phrase", "vocab"):
            return 0
        bonus = 0
        for item in self._items(leaf.value):
            n = normalized(item)
            if n and ids.get(n, set()) - {own}:
                return REFERS_BY_ID
            if n and phrases.get(n, set()) - {own}:
                bonus = REFERS_BY_TERM
        return bonus

    def _protect(self, entries: list[Entry]) -> None:
        for e in entries:
            flagged = next((leaf for leaf in e.leaves if is_protected(leaf.key, leaf.value)), None)
            if flagged is None:
                continue
            if self.config.protected == "skip":
                e.status = "protected"
            else:
                e.label = clean(flagged.value) if flagged.value is not True else flagged.key
            flagged.verdict, flagged.note = "drop", "marks the entry as protected"

    def _dedupe(self, entries: list[Entry]) -> None:
        prose = [(e, leaf) for e in entries for leaf in e.leaves
                 if leaf.kind == "sentence" and isinstance(leaf.value, str)]
        lines = {id(leaf): [normalized(x) for x in leaf.value.splitlines() if normalized(x)] for _, leaf in prose}
        seen: dict[str, Leaf] = {}
        for _, leaf in prose:                                        # the same text twice: keep the first
            whole = " ".join(lines[id(leaf)])
            if whole in seen:
                leaf.verdict, leaf.note = "drop", "same text as another field"
            else:
                seen[whole] = leaf
        for _, leaf in prose:                                        # a text built from smaller texts is a copy
            mine = lines[id(leaf)]
            smaller = {x for _, other in prose if other is not leaf and len(lines[id(other)]) < len(mine)
                       for x in lines[id(other)]}
            if len(mine) >= 3 and sum(x in smaller for x in mine) >= 0.9 * len(mine):
                leaf.verdict, leaf.note = "drop", "assembled from smaller fields"

    def _judge(self, e: Entry, judge: bool) -> None:
        for leaf in e.leaves:
            if leaf.verdict == "drop" and leaf.score == self.config.ambiguous_score and not leaf.note:
                if judge and self.triage is not None and self.triage.keep(e.kind or "entry", leaf.key, leaf.value):
                    leaf.verdict, leaf.note = "keep", "doubtful; the Decider kept it"
                else:
                    leaf.note = "doubtful; dropped"
            elif (leaf.verdict == "keep" and leaf.kind == "sentence" and isinstance(leaf.value, str)
                  and leaf.note != "title" and len(leaf.value.split()) >= self.config.judge_min_words
                  and self.config.judge_prose and judge and self.triage is not None
                  and not self.triage.keep_text(e.title, leaf.value)):
                leaf.verdict, leaf.note = "drop", "the Decider read it as an instruction, not knowledge"

    @staticmethod
    def _require_content(e: Entry) -> None:
        content = [leaf for leaf in e.leaves if leaf.verdict == "keep" and leaf.note != "title"]
        if not content:
            e.status = "bare"                                       # a label alone explains nothing
            return
        for leaf in e.leaves:
            if leaf.note == "title":                                # the title is kept, whatever its score
                leaf.verdict = "keep"
            elif leaf.kind == "contact" and leaf.verdict == "drop" and not leaf.note:
                leaf.verdict, leaf.note = "keep", "context: a contact detail of a kept entry"

    # ---------- rendering ----------

    @staticmethod
    def _label(e: Entry, leaf: Leaf, kept: list[Leaf]) -> str:
        """A line's label. The profile gathers leaves from all over the file, so it uses the last part of the path
        (`owner_unit`, not `config.owner_unit`), unless two kept leaves would then share a label."""
        last = leaf.key.split(".")[-1]
        if e.profile and sum(l.key.split(".")[-1] == last for l in kept) == 1:
            return last
        return leaf.key

    def _render(self, leaf: Leaf, entries: list[Entry], key: str) -> str:
        value = leaf.value
        if isinstance(value, (list, tuple)):
            items = self._items(value)
            titles = {normalized(e.id): e.title for e in entries if not e.profile}
            if leaf.kind == "vocab":
                text = "; ".join(d for d in (describe_clause(i) for i in items) if d)    # a clause with no positive term never matches
            else:
                text = "; ".join(titles.get(normalized(i), i) for i in items)
        else:
            text = clean(value)
            titles = {normalized(e.id): e.title for e in entries if not e.profile}
            if leaf.kind in ("token", "word") and normalized(text) in titles:
                text = titles[normalized(text)]
        text = redact(text, tuple(self.config.redact))
        return f"{key}: {text}" if text else ""

    # ---------- the report ----------

    def explain(self, raw: Any) -> list[Entry]:
        """What would happen to each leaf, without asking any model."""
        return self.analyse(raw, judge=False)


INTENDED_DROPS = ("marks the entry as protected", "assembled from smaller fields", "same text as another field",
                  "the Decider read it")
NATURAL = ("word", "phrase", "sentence", "vocab")


def misses(entries: list[Entry]) -> list[tuple[Entry, Leaf]]:
    """Fields dropped by score although the value reads as language: the places where a real fact may have been lost.
    Drops that were meant (a protected entry, a copy, a repeat, an instruction) are not listed."""
    return [(e, leaf) for e in entries if e.status == "ok" for leaf in e.leaves
            if leaf.verdict == "drop" and leaf.kind in NATURAL and not leaf.note.startswith(INTENDED_DROPS)]


def report_misses(entries: list[Entry]) -> str:
    found = misses(entries)
    if not found:
        return ""
    lines = ["\nPOSSIBLE MISSES: dropped, but the value looks like language. Read each one; keep it with `knowledge_names`,",
             "an `EntryRule`, or by editing the saved decision if it is knowledge."]
    for e, leaf in found:
        shown = json.dumps(leaf.value, ensure_ascii=False)
        lines.append(f"    {leaf.score:+d}  {e.title[:28]!r:30} {leaf.key:28} {shown[:44]:44}  {'; '.join(leaf.reasons)}"
                     + (f"  [{leaf.note}]" if leaf.note else ""))
    return "\n".join(lines)


def report(entries: list[Entry], show_all: bool = False) -> str:
    lines = []
    for e in entries:
        kept = [leaf for leaf in e.leaves if leaf.verdict == "keep"]
        state = {"ok": "KEEP", "protected": "SKIP (protected)", "bare": "SKIP (only a label)"}[e.status]
        if not kept and not show_all and e.status == "ok":
            continue
        lines.append(f"\n{state:20} {e.kind or '-':24} {e.title[:60]!r}  unit={e.unit or e.where}")
        for leaf in e.leaves:
            if leaf.verdict == "keep" or show_all:
                shown = json.dumps(leaf.value, ensure_ascii=False)
                lines.append(f"    {leaf.verdict:5} {leaf.score:+d}  {leaf.key:34} {shown[:46]:46}  {'; '.join(leaf.reasons)}"
                             + (f"  [{leaf.note}]" if leaf.note else ""))
    return "\n".join(lines) + report_misses(entries)


def main(argv: list[str] | None = None) -> None:
    from sources.json import read_structured
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", required=True, help="a .json or .yaml configuration file")
    parser.add_argument("--all", action="store_true", help="also list what was dropped, with the reasons")
    parser.add_argument("--misses", action="store_true",
                        help="only the dropped fields that look like language; exit status 1 when there are any")
    args = parser.parse_args(argv)
    flattener = AutoFlattener()
    entries = flattener.explain(read_structured(Path(args.file)))
    if args.misses:
        text = report_misses(entries)
        print(text.strip() or "No dropped field looks like language.")
        raise SystemExit(1 if text else 0)
    print(report(entries, args.all))
    leaves = [leaf for e in entries for leaf in e.leaves]
    kept = [leaf for e in entries if e.status == "ok" for leaf in e.leaves if leaf.verdict == "keep"]
    print(f"\n{len(kept)} of {len(leaves)} leaves kept, {sum(e.status == 'ok' and any(l.verdict == 'keep' for l in e.leaves) for e in entries)} entries "
          f"of {len(entries)}. Long text is judged by the Decider when one is given; this report asks none.")


if __name__ == "__main__":
    main()
