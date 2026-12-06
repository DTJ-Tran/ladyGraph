# Lesson 5: chunking long text

**What it is for:** converted PDFs and OCR text arrive as one long run of lines, with stamps, broken sentences and tables that lost their headers. Cutting that into good passages matters, because a passage is the unit a model reads, a translator translates, and evidence points at. The `chunking` module finds the headings, gives every passage the heading path above it, and cleans the noise.

**What you learn:** what a chunk is (`kind`, `path`, `section_type`, `text`), the small rules that keep content (rejoin a broken sentence, keep a short clause, borrow a table header), and how the chunker plugs into a markdown source.

**Needs:** nothing. Both scripts run offline.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_chunking.py` | 57 | **start here.** Chunks one messy sample note and prints every chunk with its path and checks, then lists what to notice. |
| `hello_chunking_source.py` | 39 | the same chunker used through a markdown source (`chunking:` on the source), so its passages arrive as a normal `Document`. |

## Run it

```bash
PYTHONPATH=. python tutorial/05_chunking/hello_chunking.py
```

## Good to know

- Every pattern that depends on a language or a document type (what a heading looks like, what a stamp is) is config. `docs/chunking.example.yaml` holds the patterns of the one document the chunker was tuned on, and on it the chunker reproduces the experiment's chunks exactly. Treat the defaults here as a starting point.
- `checks failed` flags a chunk that starts or ends mid-sentence. It is a hint for a person to review, never a cut.
