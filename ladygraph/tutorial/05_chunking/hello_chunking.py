"""Hello world: cut a long, messy text into passages that know which section they are in.

    PYTHONPATH=. python tutorial/05_chunking/hello_chunking.py

Converted PDFs and OCR text come as one long run of lines. The chunker finds the headings, keeps the heading path with every
passage, removes stamps, repairs a table that lost its header, and flags passages that look cut in the wrong place.
"""
from ladygraph.chunking import ChunkingConfig, chunk_document

DOC = """This note sets the spending rules of the company.

Section 1. Seminars

The limit is 2 million per person
and the office approves it.

a) A one-day seminar: limit 1 million.
b) A two-day seminar: limit 2 million.

1.1 Daily limits

| No | Item | Limit |
|---|---|---|
| 1 | Hotel | 500 |

| 2 | Taxi | 40 |
|---|---|---|
| 3 | Meals | 30 |

Section 2. Travel

Travel needs the approval of a manager.

Distribution: Finance Office
J. Smith, Director
"""

# The settings are data. Headings are patterns, highest rank first; this is the default list.
config = ChunkingConfig(
    body_starts_at_rank=2,                 # the first "Section N." ends the preamble
    end_pattern=r"Distribution:",          # the main text ends here: what follows is a signature block
)
chunks, stats = chunk_document(DOC, config)

for c in chunks:
    flag = "" if c.translate else "   <- signature block: kept out of the index"
    print(f"{c.id}  {c.kind:5} {c.section_type:15} path={c.path or '-'!r}{flag}")
    print("      ", c.text.replace("\n", " | ")[:90], "   checks failed:", c.failed or "none")

print("\ncounters:", stats)
print("""
What to notice
  - "The limit is 2 million per person" and "and the office approves it." were one sentence, split by a line break: rejoined.
  - "a) ..." and "b) ..." are short clauses with no body of their own: kept as passages, not lost in a path.
  - "1.1 Daily limits" is a heading with children, so it is a title: it appears in the path of the table below it.
  - The second table lost its header at a page break (its first row is data): it borrows the first table's column names.
  - The signature block is marked translate=False so it is not translated or indexed.""")
