"""
Shared sample data for the core tutorial.

DATA CONTEXT: a fictitious Vietnamese finance policy, "Quyết định 211" (expense limits). Pretend its text
was extracted from a PDF in a bucket; the PDF does not exist, the extracted text is written in below.
  Document  -> the source PDF as extracted, with title, scope "finance", metadata and access label "internal"
  Passage   -> two articles: "Điều 5" (client entertainment limit: max 70% of budget)
               and "Điều 6" (conference cost cap per person per day)
  Evidence  -> a pointer to the words "tối đa ≤ 70% so với dự toán" inside Điều 5 (position + hash, no text)
  Concept   -> the term "Chi phí tiếp khách" (client entertainment cost) that cites that Evidence
Every lesson imports these objects, so you see the same policy from a different angle each time.
"""
from datetime import datetime

from ladygraph.core.model import (
    Actorstamp, Concept, DocVersion, Document, Evidence, Passage, Word,
    concept_id, concept_path,
)
from ladygraph.core.normalize import faithful, fingerprint, passage_fingerprint

test_address = "gs://<your-bucket>/knowledge_base/finance/101 EXAMPLE ISSUE EXPENSE LIMITS POLICY (2).pdf"

actor_stamp = Actorstamp(by="Claude", at=datetime.now())
extractor = Actorstamp(by="extractor/v1", at=datetime.now())
human = Actorstamp(by="human:ops-finance", at=datetime.now())

raw_passages = [
    ("Điều 5", "Điều 5.  Định mức  chi phí tiếp khách\n tối đa ≤ 70% so với dự toán;  tăng tầng không quá 2 lần."),
    ("Điều 6", "Điều 6. Chi phí hội nghị không vượt quá 5.000.000 đồng/người/ngày."),
]

passages = [
    Passage(
        address=f"{test_address}#{section}",
        text=faithful(raw),
        fingerprint=passage_fingerprint(raw),
        section=section,
    )
    for section, raw in raw_passages
]

document = Document(
    address=test_address,
    scope="finance",
    unit="unit-101-example",
    shape="decompose",
    version=DocVersion(
        file="v2-checksum-abc123",
        metadata=fingerprint("finance|quy-dinh|2025-01-01"),
        passages=DocVersion.of_passages([p.fingerprint for p in passages]),
    ),
    title="Quyết định 211 ban hành định mức một số loại chi phí tại EXB",
    passages=passages,
    metadata={"document_type": "Quyết định", "document_group": "Tài chính", "topics": ["chi phí", "định mức"]},
    access_labels=["internal"],
    valid_from=datetime(2025, 1, 1),
)

# Evidence = a pointer (passage address + start/length) and a hash. It never stores the quote.
art5 = document.passages[0]                      # Điều 5, already faithfully normalized
quote = "tối đa ≤ 70% so với dự toán"            # the words that support the rule
start = art5.text.index(quote)                   # where the extractor found them

evidence = Evidence(
    id="dinh-muc-tiep-khach",                    # footnote key: the concept body cites [^dinh-muc-tiep-khach]
    resource=art5.address,                       # which passage
    passage=art5.fingerprint,                    # that passage's fingerprint (ownership is per passage)
    start=start,                                 # characters, in the faithful passage
    length=len(quote),
    fingerprint=fingerprint(quote),              # hash of ONLY those characters, not the whole passage
    unit=document.unit,                          # the change unit that contributed it
    access_labels=document.access_labels,        # copied from the document: ["internal"]
    stale_after=document.valid_until,            # evidence expires when the document does
)

concept = Concept(
    id=concept_id("finance", "ctx_demo", "chi phí tiếp khách"),
    scope="finance",
    path=concept_path("finance", ["chi phi"], "Chi phí tiếp khách"),
    type="term",
    context="ctx_demo",
    title="Chi phí tiếp khách",
    words=[
        Word(text="chi phí tiếp khách", kind="document", generated=extractor),   # what the document says
        Word(text="tiền tiếp khách", kind="user", generated=human),              # what staff type; from a human glossary
    ],
    description="Chi phí tiếp khách bị giới hạn tối đa 70% so với dự toán.",
    resource=art5.address,
    body="Mức chi tiếp khách tối đa 70% dự toán [^dinh-muc-tiep-khach].",
    evidence=[evidence],
    generated=extractor,
)
