"""Structure: a rank-based heading stack turns a long text into chunks that each know their section path.

A heading of a higher rank closes every open heading of the same or lower rank, so the path of a chunk is the chain of headings above it. Text
between headings is one chunk, a table is its own chunk, and tables that continue across a page break are merged. Rules for stamps and damage
(`ChunkingConfig`) keep OCR noise out of the text. Tuned on one document: treat the defaults as a starting point and measure on yours.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ladygraph.chunking.config import ChunkingConfig

_SEP = re.compile(r"\|[-| ]+\|")
_LETTER = re.compile(r"[^\W\d_]")
_BREAK_END = re.compile(r"[.;:!?)]$")
_LIST_MARK = re.compile(r"[^\W\d_]\)")
Block = tuple[str, object, int, "int | None"]        # (kind: heading|text|table, value, stamp tokens removed, rank)


@dataclass
class Chunk:
    kind: str                                         # "text" or "table"
    path: str
    section_type: str                                 # preamble | body | signature_block | appendix
    blocks: list = field(default_factory=list)        # text: strings; table: rows (the first row is the header)
    stamps: int = 0


def stamp_words(doc: str, cfg: ChunkingConfig) -> set[str]:
    """ASCII words and dates in the header lines: signer names, codes, times. They are stamps, not content."""
    if not cfg.head_lines:
        return set()
    head = " ".join(ln for ln in doc.replace("\\_", " ").splitlines()[:cfg.head_lines] if not ln.startswith("|"))
    return set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]+\b", head)) | set(re.findall(r"\d\d/\d\d/\d{4}", head))


def clean(text: str, cfg: ChunkingConfig, stamps: set[str]) -> tuple[str, int]:
    for old, new in cfg.replacements.items():
        text = text.replace(old, new)
    patterns = [re.compile(p) for p in cfg.stamp_patterns]
    tokens = text.split()
    kept = [t for t in tokens if t.strip(",.;:") not in stamps and not any(p.fullmatch(t) for p in patterns)]
    return " ".join(kept), len(tokens) - len(kept)


def _rank(part: str, line: str, cfg: ChunkingConfig, rxs: list[re.Pattern]) -> int | None:
    for r, rx in enumerate(rxs):
        if rx.match(part):
            if r != cfg.appendix_rank and len(part) > cfg.max_heading_chars and r not in cfg.long_heading_ranks:
                return None
            short = len(part) <= cfg.max_heading_chars
            return None if "=" in part and short and r in cfg.formula_ranks else r        # a long line is a heading whatever it holds
    return len(rxs) if cfg.label_rank and line.startswith("##") and "=" not in line else None     # the label rank sits below every other


def parse(doc: str, cfg: ChunkingConfig, stamps: set[str]) -> list[Block]:
    rxs, glue = [re.compile(p) for p in cfg.ranks], re.compile(cfg.glue) if cfg.glue else None
    split_bullets = re.compile(cfg.glued_bullets) if cfg.glued_bullets else None
    out: list[Block] = []
    lines, i = doc.splitlines()[cfg.head_lines:], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [[clean(c, cfg, stamps)[0] for c in r.strip().strip("|").split("|")] for r in lines[i:j] if not _SEP.fullmatch(r.strip())]
            out.append(("table", rows, 0, None))
            i = j
            continue
        text, removed = clean(ln.lstrip("#- ").strip(), cfg, stamps)
        for part in (glue.split(text) if glue else [text]) if ln.strip() else []:
            r = _rank(part, ln, cfg, rxs)
            if r is None and split_bullets and len(part) > 300:
                out += [("text", x, removed, None) for x in split_bullets.split(part)]
                continue
            out.append(("heading" if r is not None else "text", part, removed, r))
            if r is not None and r != len(rxs) and len(part) > cfg.max_heading_chars:
                out.append(("text", part, 0, None))                    # keep a long heading's words as text too
        i += 1
    return out


def build(blocks: list[Block], cfg: ChunkingConfig, stats: dict[str, int]) -> list[Chunk]:
    label, end = len(cfg.ranks), re.compile(cfg.end_pattern) if cfg.end_pattern else None
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []
    cur: Chunk | None = None
    phase, fresh = ("preamble" if cfg.body_starts_at_rank is not None else "body"), False
    leaf: tuple[int, str] | None = None          # the last heading, while nothing has followed it: if a sibling or a higher heading comes next, it was a clause

    def path() -> str:
        return " > ".join(t[:60] for _, t in stack)

    def bump(key: str, n: int = 1) -> None:
        stats[key] = stats.get(key, 0) + n

    def keep_leaf() -> None:
        """A heading with no text under it is itself the content (a short clause): keep its words as a chunk, with the path above it."""
        nonlocal leaf
        if leaf is not None and stack and stack[-1][1] == leaf[1]:
            chunks.append(Chunk("text", " > ".join(t[:60] for _, t in stack[:-1]), phase, [leaf[1]]))
            bump("leaf_headings_kept")
        leaf = None

    def add_text(val: str, removed: int) -> None:
        nonlocal cur, leaf
        leaf = None
        if cur is None:
            cur = Chunk("text", path(), phase)
            chunks.append(cur)
        cur.stamps += removed
        bump("stamps_removed", removed)
        if (cfg.rejoin_broken_sentences and cur.blocks and not _BREAK_END.search(cur.blocks[-1]) and val[:1].islower()
                and not _LIST_MARK.match(val)):
            bump("sentences_rejoined")
            cur.blocks[-1] += " " + val                                 # a sentence the OCR broke
        else:
            cur.blocks.append(val)

    for kind, val, removed, r in blocks:
        if kind != "table" and len(_LETTER.findall(val)) < cfg.min_letters:
            bump("stamp_only_dropped")
            continue
        if kind == "heading" and r == cfg.appendix_rank:
            keep_leaf()
            phase, stack, cur, fresh = "appendix", [], None, True
        elif phase == "body" and kind != "table" and end and end.match(val):
            phase, stack, cur = "signature_block", [], None
        elif phase == "preamble" and kind == "heading" and r == cfg.body_starts_at_rank:
            phase = "body"
        if kind == "heading" and phase != "signature_block":
            cur = None
            if fresh and r == label and len(stack) == 1 and stack[0][0] == cfg.appendix_rank:
                stack[0] = (stack[0][0], stack[0][1].rstrip(":") + " " + val)       # the appendix's title line
            else:
                if leaf is not None and r <= stack[-1][0]:
                    keep_leaf()                                             # a sibling or a higher heading: the last one had no body
                leaf = None if leaf is not None and r > stack[-1][0] else leaf
                while stack and stack[-1][0] >= r:
                    stack.pop()
                stack.append((r, val.rstrip(":") if r == cfg.appendix_rank else val))
                leaf = (r, val) if r not in (label, cfg.appendix_rank) else None
        elif kind == "table":
            cur, leaf = None, None
            last = chunks[-1] if chunks else None
            if last and last.kind == "table" and last.path == path() and last.blocks[0] == val[0]:
                last.blocks += val[1:]
                bump("table_continuations_merged")
            else:
                chunks.append(Chunk("table", path(), phase, val))
        else:
            fresh = False
            add_text(val, removed)
    keep_leaf()
    return chunks
