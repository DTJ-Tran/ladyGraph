"""Tables as text a model can read: every cell keeps its column name, and the damage a page break leaves is repaired.

`table_parts` groups rows into parts of about `table_group_chars`, each row as `column: value; ...`. A fragment that lost its header (the OCR made
a data row the header, so column names read "col3" or "12.5") is serialised with the last good header of the same width, one row per line:
`Row <id> | <column>: <value> | ...`; duplicate column names get [1], [2]; an empty cell is written "(empty)", never dropped; a cell holding several
numbers is spread over the blank number columns. Not ported from the experiment: re-joining a phrase that the OCR cut over several columns.
"""
from __future__ import annotations

import collections
import re

from ladygraph.chunking.config import ChunkingConfig

EMPTY = "(empty)"
_NUM = re.compile(r"\d+(?:[.,]\d+)?%?")
_ONLY_NUMS = re.compile(r"(\d+(?:[.,]\d+)?%?\s*)+")


def _isnum(x: str) -> bool:
    return bool(_ONLY_NUMS.fullmatch(x.strip()))


def good(header: list[str]) -> bool:
    """A header has names: its first cell is not empty or a bare number, and at most one cell is empty."""
    return bool(header) and not re.fullmatch(r"\d*", header[0].strip()) and sum(map(bool, header)) >= len(header) - 1


def names(header: list[str]) -> list[str]:
    total, seen, out = collections.Counter(header), collections.Counter(), []
    for h in header:
        seen[h] += 1
        out.append((f"{h} [{seen[h]}]" if total[h] > 1 else h) or "(unnamed)")
    return out


def fix_row(row: list[str], width: int) -> list[str]:
    row = list(row)
    while len(row) < width:                                   # fewer cells than columns: spread a multi-number cell over the gap
        j = next((k for k, x in enumerate(row) if k > 2 and _isnum(x) and len(_NUM.findall(x)) > 1), None)
        if j is None:
            if row and row[-1].endswith("%"):                 # the blanks sit before a trailing ceiling such as "150%"
                row[-1:] = [""] * (width - len(row)) + row[-1:]
            break
        nums = _NUM.findall(row[j])
        take = min(len(nums), width - len(row) + 1)
        row[j:j + 1] = nums[:take - 1] + [" ".join(nums[take - 1:])]
    return row + [""] * (width - len(row)) if len(row) < width else row[:width]


def serialise(header: list[str], rows: list[list[str]], width: int) -> str:
    nm = names(header)
    rows = [fix_row(r, width) for r in rows]
    return "\n".join(f"Row {r[0] or '-'} | " + " | ".join(f"{h}: {x or EMPTY}" for h, x in zip(nm[1:], r[1:])) for r in rows)


def plain_rows(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["; ".join(f"{h or 'col' + str(j)}: {x}" for j, (h, x) in enumerate(zip(header, r)) if x) for r in rows] or [""]


def group(lines: list[str], limit: int) -> list[list[int]]:
    out, cur, size = [], [], 0
    for i, ln in enumerate(lines):
        if cur and size + len(ln) > limit:
            out.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += len(ln)
    return out + [cur]


def _mismatch(header: list[str], rows: list[list[str]], numeric: re.Pattern | None) -> int:
    if numeric is None:
        return 0
    return sum(1 for r in rows for k, x in enumerate(r[:len(header)]) if numeric.search(header[k]) and x and not _isnum(x) and len(x) > 12)


class TableRepairer:
    """Keeps the good headers it has seen, in document order. `parts(blocks)` returns (the text parts of one table chunk, whether it was repaired)."""

    def __init__(self, cfg: ChunkingConfig):
        self.cfg, self.seen = cfg, []
        self._damaged = re.compile(cfg.damaged_table)
        self._numeric = re.compile(cfg.numeric_columns) if cfg.numeric_columns else None

    def parts(self, blocks: list[list[str]]) -> tuple[list[str], bool]:
        header, body = blocks[0], blocks[1:]
        width, plain = len(header), plain_rows(header, body)
        damaged = self.cfg.repair_tables and bool(self._damaged.search("\n".join(plain)))
        rows, used = body, header
        if damaged and not good(header):
            ok = [h for h in self.seen if len(h) in (width, width + 1)]
            alt = min(reversed(ok), key=lambda h: _mismatch(h, blocks, self._numeric)) if ok else None
            if alt:
                used, rows, width = alt, blocks, len(alt)          # the first row was data: the borrowed header names it
        borrowed = damaged and rows is blocks                     # the header row is data: it joins the first group
        if good(header):
            self.seen.append(header)
        lines = [serialise(used, [r], width) for r in rows] if damaged else plain
        out = []
        for n, g in enumerate(group(plain, self.cfg.table_group_chars)):      # groups are sized by the original rows, as the repaired text is longer
            ix = ([0] if borrowed and n == 0 else []) + [i + (1 if borrowed else 0) for i in g]
            out.append("\n".join(lines[i] for i in ix if i < len(lines)))
        return out, damaged
