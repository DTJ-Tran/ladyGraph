"""Markdown source: knowledge kept as markdown files, one Document per section (INTERFACE §7, shape `decompose`).

    - name: notes
      kind: markdown
      scheme: md
      path: knowledge/{scope}              # a folder (every .md below it), one file, or a glob; {scope} is replaced
      split_level: 2                       # a heading of this level or higher starts a new Document

How a file is read:
  * Optional YAML front matter between `---` lines. `title`, `access_labels` (or `access`, `confidentiality`),
    `valid_from` (or `effective_date`) and `valid_until` (or `expiry_date`) fill Document fields. A `status` listed in
    `skip_status` (default draft and deprecated) leaves the whole file out. Every other key is metadata.
  * Headings (`#` to `######`, not inside a code fence) split the file. The text under a heading of level
    `split_level` or higher, with its deeper headings, is one Document. Text before the first heading is its own
    Document. The heading path ("Expense policy > Approval limits") is the passage section.
  * Inside a Document the text is cut at blank lines into blocks. A code fence or a table stays in one block.
    Neighbouring blocks under the same heading are joined up to `target_chars`, so a passage is a few sentences,
    not one line.
  * The Document unit is `<file path without .md>~<heading slug>`. Passage anchors are `<heading slug>/p<n>`, so
    adding text under one heading does not move the anchors under the others.

Text stays as written. Only line endings are normalized, so the Resolver gets back the same words.
For legal documents with numbered articles use the host_app parser (`services/parser.py`), not this one.
"""
import glob
import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ladygraph.chunking.config import ChunkingConfig
from ladygraph.core.model import Shape
from ladygraph.core.normalize import slug
from ladygraph.sources.flatten import FlatSource, Part, Record, as_date, as_list, clean, is_blank

log = logging.getLogger("ladygraph.sources.markdown")

_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
_FENCE = re.compile(r"^[ \t]*(```|~~~)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")

_TITLE, _STATUS = "title", "status"
_LABEL_KEYS = ("access_labels", "access", "confidentiality")
_FROM_KEYS = ("valid_from", "effective_date")
_UNTIL_KEYS = ("valid_until", "expiry_date")
_RESERVED = {_TITLE, _STATUS, *_LABEL_KEYS, *_FROM_KEYS, *_UNTIL_KEYS}


class MarkdownSourceConfig(BaseModel):
    kind: Literal["markdown"] = "markdown"
    name: str
    scheme: str
    document_scheme: str | None = None
    shape: Shape = "decompose"
    scope: str | None = None
    path: str                                     # folder, file or glob; {scope} is replaced
    split_level: int = Field(default=2, ge=1, le=6)
    target_chars: int = Field(default=800, ge=1)
    skip_status: list[str] = ["draft", "deprecated"]
    metadata: dict[str, str] = {}                 # metadata key -> front matter key. Default: every other key
    chunking: ChunkingConfig | None = None        # a long, loosely structured text (OCR, converted PDF): cut by a rank-based heading stack (chunking/)


@dataclass(frozen=True)
class MarkdownFile:
    path: str                                     # relative, with forward slashes
    text: str


# ---------- reading files ----------

def find_files(template: str, scope: str, base_dir: Path | None) -> list[MarkdownFile]:
    target = Path(template.replace("{scope}", scope)).expanduser()
    if not target.is_absolute() and base_dir is not None:
        target = base_dir / target
    wildcard = next((i for i, part in enumerate(target.parts) if set(part) & set("*?[")), None)
    if wildcard is not None:                      # a glob: files are named relative to the folder before the first wildcard
        root = Path(*target.parts[:wildcard])
        found = sorted(Path(p) for p in glob.glob(str(target), recursive=True) if Path(p).is_file())
    elif target.is_dir():
        root = target
        found = sorted(p for p in target.rglob("*.md") if not any(x.startswith(".") for x in p.relative_to(root).parts))
    elif target.is_file():
        found, root = [target], target.parent
    else:
        raise FileNotFoundError(f"markdown path does not exist: {target}")
    return [MarkdownFile(p.relative_to(root).as_posix(), p.read_text(encoding="utf-8")) for p in found]


def split_front_matter(text: str, path: str) -> tuple[dict[str, Any], str]:
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: front matter is not valid YAML: {error}") from error
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: front matter must be a mapping")
    return meta, text[match.end():]


# ---------- the flattener ----------

def _heading_text(raw: str) -> str:
    return " ".join(re.sub(r"[*_`]+", "", _LINK.sub(r"\1", raw)).split())


@dataclass
class _Unit:
    slug: str
    title: str
    blocks: list[tuple[str, str, str]]            # (heading slug, section path, text)


class MarkdownFlattener:
    def __init__(self, config: MarkdownSourceConfig):
        self.config = config

    def flatten(self, scope: str, raw: list[MarkdownFile]) -> list[Record]:
        records: list[Record] = []
        for file in raw:
            records.extend(self._file(file))
        return records

    def _file(self, file: MarkdownFile) -> list[Record]:
        cfg = self.config
        front, body = split_front_matter(file.text, file.path)
        if clean(front.get(_STATUS)).lower() in {s.lower() for s in cfg.skip_status}:
            return []
        stem = file.path[:-3] if file.path.lower().endswith(".md") else file.path
        front_title = clean(front.get(_TITLE))
        metadata = ({k: front[f] for k, f in cfg.metadata.items() if f in front}
                    if cfg.metadata else {k: v for k, v in front.items() if k not in _RESERVED})
        metadata = {k: v for k, v in metadata.items() if not is_blank(v)}
        labels = [label for key in _LABEL_KEYS for label in as_list(front.get(key))]
        valid_from = _first_date(front, _FROM_KEYS)
        valid_until = _first_date(front, _UNTIL_KEYS)

        if cfg.chunking is not None:
            record = self._structured(body, stem, front_title or Path(stem).name, metadata, labels, valid_from, valid_until)
            return [record] if record.parts else []
        records = []
        for unit in self._units(body, front_title, Path(stem).name):
            parts = self._passages(unit)
            if not parts:
                continue
            records.append(Record(unit=f"{stem}~{unit.slug}", title=unit.title, parts=parts, metadata=dict(metadata),
                                  access_labels=list(labels), valid_from=valid_from, valid_until=valid_until))
        return records

    def _structured(self, body, stem, title, metadata, labels, valid_from, valid_until) -> Record:
        """One Record per file; its passages are the chunks, each with the heading chain above it as its section. A signature block is left out."""
        from ladygraph.chunking import chunk_document
        chunks, stats = chunk_document(body, self.config.chunking)
        log.info("%s: %d chunks (%s); %d flagged by the start/end/bracket checks", stem, len(chunks), stats,
                 sum(bool(c.failed) for c in chunks))
        parts = [Part(anchor=c.id, text=c.text, section=c.path) for c in chunks if c.translate and c.text.strip()]
        return Record(unit=stem, title=title, parts=parts, metadata=dict(metadata), access_labels=list(labels),
                      valid_from=valid_from, valid_until=valid_until)

    def _units(self, body: str, front_title: str, stem: str) -> list[_Unit]:
        """Cut the body into Documents at headings of `split_level` or higher."""
        used: dict[str, int] = {}

        def unique(text: str) -> str:
            base = slug(text)
            used[base] = used.get(base, 0) + 1
            return base if used[base] == 1 else f"{base}-{used[base]}"

        units = [_Unit(unique("intro"), front_title or stem, [])]
        stack: list[tuple[int, str]] = []
        current_slug, buffer, in_fence = units[0].slug, [], False

        def flush() -> None:
            text = "\n".join(buffer).strip()
            buffer.clear()
            if text:
                units[-1].blocks.append((current_slug, " > ".join(t for _, t in stack), text))

        for line in body.split("\n"):
            if _FENCE.match(line):
                in_fence = not in_fence
            heading = None if in_fence else _HEADING.match(line)
            if heading:
                flush()
                level, text = len(heading.group(1)), _heading_text(heading.group(2))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
                current_slug = unique(text)
                if level <= self.config.split_level:
                    crumbs = " > ".join(t for _, t in stack)
                    title = crumbs if front_title in ("", stack[0][1]) else f"{front_title} > {crumbs}"
                    units.append(_Unit(current_slug, title, []))
            elif not in_fence and not line.strip():
                flush()
            else:
                buffer.append(line.rstrip())
        flush()
        return units

    def _passages(self, unit: _Unit) -> list[Part]:
        """Join neighbouring blocks under one heading up to `target_chars`."""
        groups: list[list[tuple[str, str, str]]] = []
        for block in unit.blocks:
            same_heading = groups and groups[-1][-1][0] == block[0]
            if same_heading and sum(len(b[2]) + 2 for b in groups[-1]) + len(block[2]) <= self.config.target_chars:
                groups[-1].append(block)
            else:
                groups.append([block])
        counts: dict[str, int] = {}
        parts = []
        for group in groups:
            heading_slug, section, _ = group[0]
            counts[heading_slug] = counts.get(heading_slug, 0) + 1
            parts.append(Part(anchor=f"{heading_slug}/p{counts[heading_slug]}",
                              text="\n\n".join(b[2] for b in group), section=section))
        return parts


def _first_date(front: dict[str, Any], keys: tuple[str, ...]) -> date | None:
    for key in keys:
        if not is_blank(front.get(key)):
            return as_date(front[key])
    return None


class MarkdownSource(FlatSource):
    def __init__(self, config: MarkdownSourceConfig, base_dir: Path | None = None):
        self.config = config
        super().__init__(
            name=config.name, scheme=config.scheme, shape=config.shape, document_scheme=config.document_scheme,
            scope=config.scope, flattener=MarkdownFlattener(config),
            load=lambda scope: find_files(config.path, scope, base_dir),
        )
