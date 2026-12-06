"""Chunk quality checks. They flag a chunk for review; they never cut or change one.

`failed` finds chunks that start or end mid-sentence or leave a bracket open. On one document, 9 of 14 flags were really bad chunks, and a
coherence score found none of them. `z_dips` finds, inside a chunk, a step between two blocks whose similarity is unusually low: a heading may be
missing there. That one is a hint only: it needs vectors (an `Embedder`) and it flagged many chunks that were fine.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

_START_MARK = "-•+([“\""
_LIST_MARK = re.compile(r"[^\W\d_]\)")
_END = re.compile(r"[.;:!?)”\"\]%]$")


def _starts_ok(line: str) -> bool:
    return bool(line) and (line[0].isupper() or line[0].isdigit() or line[0] in _START_MARK or bool(_LIST_MARK.match(line)))


def balanced(text: str) -> bool:
    text = re.sub(r"(^|\s)[^\W\d_]{1,2}\)", " ", text)                       # list markers such as "a)" are not brackets
    stack, pairs = [], {")": "(", "]": "["}
    for ch in text:
        if ch in "([":
            stack.append(ch)
        elif ch in ")]" and (not stack or stack.pop() != pairs[ch]):
            return False
    return not stack and text.count('"') % 2 == 0 and text.count("“") == text.count("”")


def failed(kind: str, text: str) -> list[str]:
    """The checks a chunk fails, from "start", "end", "brackets". A table has no sentence end."""
    lines = text.strip().splitlines() or [""]
    checks = (("start", _starts_ok(lines[0].lstrip())), ("end", kind == "table" or bool(_END.search(lines[-1].rstrip()))), ("brackets", balanced(text)))
    return [name for name, ok in checks if not ok]


def z_dips(vectors, sizes: Sequence[int], threshold: float = -1.5) -> list[list[int]]:
    """`vectors`: unit-length vectors of every text block, in order; `sizes`: blocks per chunk. For each chunk, the block positions j where the step
    j-1 -> j stays inside the chunk but the similarity to its neighbour is more than |threshold| standard deviations under the document's mean."""
    import numpy as np
    v = np.asarray(vectors, dtype=float)
    if len(v) < 3:
        return [[] for _ in sizes]
    sim = (v[:-1] * v[1:]).sum(1)
    spread = sim.std()
    z = (sim - sim.mean()) / spread if spread else np.zeros_like(sim)
    out, k = [], 0
    for n in sizes:
        out.append([j + 1 for j in range(n - 1) if z[k + j] < threshold])
        k += n
    return out
