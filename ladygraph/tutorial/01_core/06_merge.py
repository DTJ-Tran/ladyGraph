"""
Lesson 1f: merging contributions (core/merge.py).

DATA CONTEXT: the single Concept "Chi phí tiếp khách" from sample_data.py, followed through its life:
  1. created from the first extraction   2. rewritten by a human (human wins)
  3. its passage is replaced -> deleted, or deprecated if a human had verified it
  4. a duplicate concept "Tiền tiếp khách" is merged into it
"""
from ladygraph.core.merge import apply_contribution, merge_concepts
from ladygraph.core.model import Contribution, Word

from sample_data import document, art5, concept, human

def contribution(concepts, replaces=None):
    return Contribution(scope="finance", unit=document.unit, version=document.version,
                        replaces=replaces, access_labels=["internal"], stale_after=None, concepts=concepts)

# 1. First contribution: the concept does not exist yet -> created.
store = apply_contribution({}, contribution([concept]))
print(store.events)                                  # [('created', 'cpt_...')]

# 2. Same unit contributes again; a human rewrote the description. Human content wins over the extractor.
edited = concept.model_copy(update={"description": "Chi tiếp khách tối đa 70% dự toán, cần duyệt trước.",
                                    "generated": human,
                                    "words": [Word(text="chi tiếp khách", kind="document", generated=human)]})
store = apply_contribution(store.concepts, contribution([edited]))
merged = store.concepts[concept.id]
print(store.events, merged.description)
print([w.text for w in merged.words])                # old word kept, new word added (words are unioned)

# 3. The passage is replaced and the new extraction no longer supports the concept.
#    No evidence left and no human verified it -> deleted.
gone = apply_contribution(store.concepts, contribution([], replaces=[art5.fingerprint]))
print(gone.events, concept.id in gone.concepts)      # [('deleted', ...)] False

#    A human verified it before -> kept as deprecated instead of deleted.
verified = {concept.id: merged.model_copy(update={"verified": [human]})}
kept = apply_contribution(verified, contribution([], replaces=[art5.fingerprint]))
print(kept.events, kept.concepts[concept.id].status) # [('deprecated', ...)] deprecated

# 4. Two concepts mean the same thing: merge. The older id survives; the other becomes a Redirect.
duplicate = concept.model_copy(update={"id": "cpt_duplicate", "title": "Tiền tiếp khách"})
survivor, redirect = merge_concepts(concept, duplicate)
print(survivor.id == concept.id, redirect.merged_into == concept.id, redirect.status)   # True True deprecated
