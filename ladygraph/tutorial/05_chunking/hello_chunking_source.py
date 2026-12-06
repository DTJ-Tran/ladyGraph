"""Hello world: use the chunker through a markdown source, so its passages enter the normal pipeline.

    PYTHONPATH=. python tutorial/05_chunking/hello_chunking_source.py

In a real deployment this is the `chunking:` option on a `kind: markdown` source in ladygraph.yaml (see docs/CONFIG.md).
"""
import tempfile
from datetime import datetime
from pathlib import Path

from ladygraph.chunking import ChunkingConfig
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.sources.markdown import MarkdownSource, MarkdownSourceConfig

NOTE = """---
title: Spending rules
---
Section 1. Seminars

The limit is 2 million per person.

Section 2. Travel

Travel needs the approval of a manager.
"""

with tempfile.TemporaryDirectory() as folder:
    Path(folder, "rules.md").write_text(NOTE, encoding="utf-8")
    config = MarkdownSourceConfig(name="rules", scheme="rules", path="*.md", chunking=ChunkingConfig())
    source = MarkdownSource(config, Path(folder))

    now = datetime.now(DEFAULT_TZ)
    manifest = source.manifest("demo", now)                    # cheap: units and versions, no text
    print("units:", list(manifest))

    doc = source.read("demo", "rules")                         # one Document; its passages are the chunks
    print(f"\nDocument {doc.title!r} with {len(doc.passages)} passages:")
    for p in doc.passages:
        print(f"  {p.address.split('#')[-1]}  section={p.section!r:24} text={p.text!r}")
