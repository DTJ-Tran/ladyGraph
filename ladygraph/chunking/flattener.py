"""From a long text to passages: parse, clean, chunk, check. `chunk_document` is pure; `StructuredMarkdownFlattener` plugs it into a markdown source."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ladygraph.chunking.config import ChunkingConfig
from ladygraph.chunking.quality import failed, z_dips
from ladygraph.chunking.structure import build, parse, stamp_words
from ladygraph.chunking.tables import TableRepairer


@dataclass
class ChunkOut:
    id: str
    kind: str                       # "text" or "table"
    path: str                       # the heading chain above it
    section_type: str               # preamble | body | signature_block | appendix
    text: str
    translate: bool                 # False for the signature block: signer names and stamps are not content
    failed: list[str] = field(default_factory=list)                 # start / end / brackets
    maybe_missed_heading: list[str] = field(default_factory=list)   # a hint, with an embedder only
    repaired: bool = False


def chunk_document(doc: str, cfg: ChunkingConfig, embedder=None) -> tuple[list[ChunkOut], dict[str, int]]:
    """(chunks in document order, counters). With an `embedder`, text chunks also get `maybe_missed_heading` hints."""
    stats: dict[str, int] = {}
    chunks = build(parse(doc, cfg, stamp_words(doc, cfg)), cfg, stats)
    live = [c for c in chunks if c.kind == "text" and c.section_type != "signature_block"]
    dips: dict[int, list[int]] = {}
    if embedder is not None and live:
        import numpy as np
        flat = [b for c in live for b in c.blocks]
        vecs = np.asarray(embedder.embed(flat, kind="document"), dtype=float)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        dips = dict(zip(map(id, live), z_dips(vecs, [len(c.blocks) for c in live])))
    repairs = [(re.compile(r.pattern), r.replace) for r in cfg.repairs]
    tables, out = TableRepairer(cfg), []
    for c in chunks:
        texts, fixed = tables.parts(c.blocks) if c.kind == "table" else (["\n".join(c.blocks)], False)
        for text in texts:
            original = text
            if c.kind == "text":
                for rx, rep in repairs:
                    text = rx.sub(rep, text)
            out.append(ChunkOut(id=f"c{len(out):03d}", kind=c.kind, path=c.path, section_type=c.section_type, text=text.strip(),
                                translate=c.section_type != "signature_block", failed=failed(c.kind, text),
                                maybe_missed_heading=[c.blocks[j][:80] for j in dips.get(id(c), [])], repaired=fixed or text != original))
    return out, stats
