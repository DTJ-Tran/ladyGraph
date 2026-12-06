"""The `chunking:` section of ladygraph.yaml: how a long, loosely structured text (an OCR'd document, a converted PDF) is cut into passages.

    chunking:
      ranks: ['Appendix\\s+\\w+', 'Chapter\\s', 'Section\\s+\\d+\\.', '\\d+\\.\\d+\\.?|\\d+\\.\\s', '[a-z]\\)']   # heading patterns, highest rank first
      body_starts_at_rank: 2          # the first heading of this rank ends the preamble
      end_pattern: 'Distribution:|Signed'     # the main body ends here; what follows (a signature block) is kept but not translated
      head_lines: 0                   # lines at the top that hold stamps (signer, time, code): their words become stamp words to remove
      stamp_patterns: ['\\d\\d:\\d\\d(:\\d\\d)?:?']    # a token that matches one of these whole is a stamp
      repairs: [{pattern: '\\s+-\\s+', replace: "\\n- "}]   # regex fixes for damage the OCR left in text chunks

Every pattern that is specific to a language or a document is here, not in code. With no `chunking:` section the markdown source cuts at headings as
before. docs/chunking.example.yaml holds the patterns of the document these rules were first tuned on, which is the one measurement behind them.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_RANKS = [r"(?i)appendix\s+\w+", r"(?i)chapter\s", r"(?i)(section|article)\s+\d+\.", r"\d+\.\d+\.?|\d+\.\s", r"[a-z]\)"]


class Repair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pattern: str
    replace: str


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ranks: list[str] = Field(default_factory=lambda: list(DEFAULT_RANKS), min_length=1)   # a line that starts like this is a heading of that rank
    label_rank: bool = True                    # an unranked markdown `##` line (a label such as "Where:") is a heading below every rank
    max_heading_chars: int = Field(default=160, ge=20)
    long_heading_ranks: list[int] = []         # these ranks may be longer than that; the heading's words are then also kept as text
    formula_ranks: list[int] = []              # a SHORT line holding "=" is not a heading of these ranks (it is a formula); a long one still is
    glue: str | None = None                    # regex: where a heading is glued after text, the line is split there (a lookbehind and a lookahead)
    glued_bullets: str | None = None           # regex: a text line over 300 characters is split into separate blocks here
    body_starts_at_rank: int | None = None     # None: the text starts in the body
    appendix_rank: int | None = 0              # a heading of this rank resets the heading path and starts an "appendix"
    end_pattern: str | None = None             # the main body ends at a line matching this: the rest is a "signature_block"
    head_lines: int = Field(default=0, ge=0)   # leading lines skipped as a header; their ASCII words and dates are stamp words
    stamp_patterns: list[str] = []
    replacements: dict[str, str] = {"&lt;": "<", "&gt;": ">", "&amp;": "&"}
    min_letters: int = Field(default=4, ge=0)  # a block with fewer letters is a stamp or a stray mark and is dropped
    table_group_chars: int = Field(default=600, ge=50)
    repair_tables: bool = True                 # reuse a good header for a table fragment that lost its own; name duplicate columns; mark empty cells
    damaged_table: str = r"(^|\n)(col\d+|\d+(\.\d+)?): "   # what a flattened table looks like when a data row sits where the column names belong
    numeric_columns: str | None = None         # regex of column names that hold numbers: a header with number columns over text cells is not chosen
    repairs: list[Repair] = []                 # regex fixes applied to text chunks
    rejoin_broken_sentences: bool = True

    @model_validator(mode="after")
    def _patterns_are_usable(self) -> "ChunkingConfig":
        """A pattern that cannot compile, or that matches the empty string, would cut or rewrite text everywhere. Refuse it here."""
        named = [("ranks", p, True) for p in self.ranks] + [("repairs", r.pattern, False) for r in self.repairs]
        named += [(n, p, False) for n, p in [("glue", self.glue), ("glued_bullets", self.glued_bullets), ("end_pattern", self.end_pattern)] if p]
        named += [("stamp_patterns", p, False) for p in self.stamp_patterns]
        for name, pattern, at_start in named:
            try:
                rx = re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"{name}: {pattern!r} is not a valid pattern ({exc})") from exc
            if (rx.match("") if at_start else rx.search("")) is not None and name != "glue":
                raise ValueError(f"{name}: {pattern!r} matches the empty string, so it would match everywhere")
        return self

    @model_validator(mode="after")
    def _ranks_exist(self) -> "ChunkingConfig":
        n = len(self.ranks)
        for name in ("long_heading_ranks", "formula_ranks"):
            if any(not 0 <= r < n for r in getattr(self, name)):
                raise ValueError(f"{name} must be rank numbers from 0 to {n - 1}")
        for name in ("body_starts_at_rank", "appendix_rank"):
            value = getattr(self, name)
            if value is not None and not 0 <= value < n:
                raise ValueError(f"{name} must be a rank number from 0 to {n - 1}")
        return self


def load_chunking_config(path: Path | str) -> ChunkingConfig | None:
    """The `chunking:` section of a ladygraph.yaml, or None when the file has none."""
    with open(path, encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("chunking")
    return ChunkingConfig.model_validate(section) if section is not None else None
