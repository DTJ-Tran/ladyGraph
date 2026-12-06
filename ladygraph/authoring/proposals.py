"""What the agent wrote, made safe: repaired YAML, validated entries, confidence capped by evidence, glossary-format output.

Agents write YAML with unquoted colons ("source: web search: ..."), so values are quoted before parsing. A `high` confidence
has to be earned in code, not claimed: a logged search for the term, or the documents spelling it out ("... (THKH)"). Everything
written is `status: proposed`; a person approves entries (`approve` in the CLI) before the translator's gate enforces them.
"""
import json
import re
from pathlib import Path
from typing import Iterable, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from ladygraph.core.normalize import for_matching

_FIELD = re.compile(r"^(\s+)(en|source|kind|confidence|status|keep_original):\s*(.*)$")
_SAFE = re.compile(r"""^(".*"|'.*'|true|false|null|high|medium|low|proposed|public|internal)$""")
_BREAKS = re.compile(r"""(: | \#|^[\[{&*!|>%@`#'"-])""")     # what would make a plain YAML value invalid
_NONE = (None, "", "null", "None", "none", "UNKNOWN", "unknown", "N/A")


class Proposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    en: str | None = None
    keep_original: bool = False
    kind: Literal["public", "internal"] = "internal"
    source: str = ""
    confidence: Literal["high", "medium", "low"] = "low"


def repair_yaml(text: str) -> tuple[str, int]:
    """Quote every field value that is not already a plain scalar (harmless). Returns the text and how many values NEEDED it, meaning
    plain YAML could not read them (an unquoted colon, a leading bracket): that is what the agent got wrong."""
    out, quoted = [], 0
    for line in text.splitlines():
        m = _FIELD.match(line)
        if m and m.group(3) and not _SAFE.match(m.group(3)):
            quoted += bool(_BREAKS.search(m.group(3)))
            line = f'{m.group(1)}{m.group(2)}: "{m.group(3).replace(chr(34), chr(92) + chr(34))}"'
        out.append(line)
    return "\n".join(out), quoted


def parse_proposals(text: str, candidates: Iterable[str]) -> tuple[dict[str, Proposal], dict[str, int]]:
    """{term: Proposal} for the terms that were asked about, plus counts of what was repaired or dropped."""
    fixed, quoted = repair_yaml(text)
    try:
        raw = (yaml.safe_load(fixed) or {}).get("terms") or {}
    except yaml.YAMLError as e:
        raise ValueError(f"the agent's file is not readable YAML even after repair: {e}") from e
    allowed, props, dropped = set(candidates), {}, 0
    for term, entry in raw.items():
        if term not in allowed or not isinstance(entry, dict):
            dropped += 1
            continue
        entry = {**entry, "en": None if entry.get("en") in _NONE else str(entry["en"])}
        entry["keep_original"] = entry.get("keep_original") is True
        for key, valid in (("kind", ("public", "internal")), ("confidence", ("high", "medium", "low"))):
            if entry.get(key) not in valid:
                entry.pop(key, None)
        props[term] = Proposal.model_validate({**entry, "source": str(entry.get("source", ""))[:160]})
    return props, {"quoted_values": quoted, "dropped_not_asked": dropped}


def explicit_expansion(term: str, texts: Iterable[str]) -> bool:
    """True when some text spells the term out: the words just before "(TERM)" start with its letters."""
    letters = for_matching(term).replace(" ", "")
    if len(letters) < 2:
        return False
    rx = re.compile(r"((?:\S+\s+){%d})\(\s*%s\s*\)" % (len(letters), re.escape(term)))
    return any("".join(for_matching(w)[:1] for w in m.group(1).split()) == letters for t in texts for m in rx.finditer(t))


def searched_terms(log: Path) -> list[str]:
    """The queries the guarded search tool ran (one JSON line each)."""
    if not log.exists():
        return []
    return [json.loads(line)["query"].lower() for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("{")]


def cap_confidence(props: dict[str, Proposal], queries: list[str], texts: list[str]) -> int:
    """`high` stays only with a logged search that names the term or an expansion in the documents; else it becomes `medium`."""
    capped = 0
    for term, p in props.items():
        if p.confidence == "high" and not (any(term.lower() in q for q in queries) or explicit_expansion(term, texts)):
            p.confidence, capped = "medium", capped + 1
        if p.en is None:
            p.confidence = "low"
    return capped


def to_glossary_yaml(props: dict[str, Proposal], header: str) -> tuple[str, list[str]]:
    """Text in the llm/glossary.yaml format (every entry `status: proposed`), and the terms left unresolved (no English)."""
    entries = [{"vi": [term], "en": p.en, "expect": [p.en.lower()], "status": "proposed", "kind": p.kind,
                "confidence": p.confidence, "source": p.source, "keep_original": p.keep_original}
               for term, p in props.items() if p.en]
    unresolved = [term for term, p in props.items() if not p.en]
    text = f"# {header}\n" + yaml.safe_dump({"terms": entries}, allow_unicode=True, sort_keys=False, width=140)
    if unresolved:
        text += "\n# unresolved (no English rendering; a person decides): " + ", ".join(unresolved) + "\n"
    return text, unresolved
