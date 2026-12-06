"""
Lesson 1d: contexts and the registry (core/registry.py).

DATA CONTEXT: a small tree of Contexts for scope "finance", with 3-number vectors standing in for embeddings.
  Chi phí (expense)  -> Tiếp khách (entertainment), Hội nghị (conference)
  Nhân sự (HR)
The word "chi phí tiếp khách" from Điều 5 is placed in the tree one level at a time.
A Context is the setting that gives a word its meaning, e.g. "tiếp khách" under expenses, not under HR.
"""
from datetime import datetime

from ladygraph.core.model import Actorstamp, Context, ContextChoice, context_id
from ladygraph.core.normalize import fingerprint
from ladygraph.core.registry import ContextRegistry

from sample_data import passages

# Tiny 3-d vectors stand in for real embeddings: [expense policy, hr policy, loans].
def ctx(parent, label, vec, seen=None):
    return Context(id=context_id("finance", parent, label), scope="finance", parent=parent, label=label,
                   embedding=vec, metadata_seen=seen or {}, created_at=datetime(2025, 1, 1))

chi_phi = ctx(None, "Chi phí", [1.0, 0.0, 0.0], {"topics": ["chi phí"]})
nhan_su = ctx(None, "Nhân sự", [0.0, 1.0, 0.0], {"topics": ["lương"]})
tiep_khach = ctx(chi_phi.id, "Tiếp khách", [0.9, 0.1, 0.0], {"section": ["Điều 5"]})
hoi_nghi = ctx(chi_phi.id, "Hội nghị", [0.8, 0.0, 0.2], {"section": ["Điều 6"]})

registry = ContextRegistry("finance", [chi_phi, nhan_su, tiep_khach, hoi_nghi])

print(registry.path(tiep_khach.id))               # ['Chi phí', 'Tiếp khách']
print([c.label for c in registry.children(None)])  # top level of the domain

# Placing the word "chi phí tiếp khách" from Điều 5, one level at a time. Ranking only narrows; the extractor chooses.
occurrence = [0.95, 0.05, 0.0]                    # the embedding of the occurrence
meta = {"topics": ["chi phí", "định mức"]}        # the Document's metadata

level1 = registry.rank([None], occurrence, meta)
print([(c.context.label, round(c.score, 3)) for c in level1])      # Chi phí first (similar vector + metadata boost)

level2 = registry.rank([level1[0].context.id], occurrence, meta, section="Điều 5")
print([(c.context.label, round(c.score, 3)) for c in level2])      # Tiếp khách first (section boost)

# The extractor picks one and the choice is pinned so a rebuild replays it instead of asking the LLM.
choice = ContextChoice(passage_fingerprint=passages[0].fingerprint, metadata_version=fingerprint("chi phí|định mức"),
                       word="chi phí tiếp khách", context=level2[0].context.id,
                       generated=Actorstamp(by="extractor/v1", at=datetime.now()))
print(choice.context == tiep_khach.id)

# No good candidate? The extractor creates a draft Context; add() ignores an id that already exists.
registry.add(ctx(chi_phi.id, "Công tác phí", [0.7, 0.0, 0.3]))
print([c.label for c in registry.children(chi_phi.id)])
