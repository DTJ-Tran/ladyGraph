"""
Lesson 1b: the data model (core/model.py): Document, Passage, Evidence, Concept.

DATA CONTEXT: the finished objects from sample_data.py. Read them, do not rebuild them.
  Document "Quyết định 211" -> 2 Passages (Điều 5, Điều 6) -> 1 Evidence (words in Điều 5) -> 1 Concept
The question this data answers: "how much can we spend entertaining clients?" (answer: max 70% of budget).
The last block simulates re-OCR: the text shifts, and the Evidence is found again by hash.
"""
from ladygraph.core.normalize import faithful, locate

from sample_data import actor_stamp, document, art5, evidence, concept

# print(actor_stamp)

# print(document.title)
# print(len(document.passages), "passages")
# print(document.version.combined())
# for p in document.passages:
#     print(p.address, "|", p.text)

# ---------- Concept + Evidence: "how much can we spend entertaining clients?" ----------
# Evidence never stores the quote, only where it is and a hash of it.

# print(concept.title, "|", concept.trust_tier(), "|", concept.access_labels)

# # Later: the document is re-OCR'd and the passage text shifts. Evidence still resolves by hash.
# moved_text = "Ghi chú mới.  " + art5.text
# print("original ->", evidence.start)
# print("moved    ->", locate(faithful(moved_text), evidence.fingerprint, evidence.length, hint_start=evidence.start))
# changed = locate(faithful(moved_text.replace("70%", "50%")), evidence.fingerprint, evidence.length)
# print("rule edited ->", changed)   # None: the quoted words are gone, so this Evidence is stale
