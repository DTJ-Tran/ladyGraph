"""LlmOkfExtractor with a scripted LLM: grounding, placement, pins, relations, and the update loop."""
from datetime import datetime

import pytest

from core.model import Actorstamp, Context, ContextChoice, DocVersion, Document, Passage
from core.normalize import faithful, locate, passage_fingerprint
from core.ontology import Ontology
from core.pipeline import changed_passages, replaces_for, run_update
from core.registry import ContextRegistry
from core.validate import validate_contribution
from core.validity import DEFAULT_TZ
from embedding import HashEmbedder
from extractors.llm_okf import ContextPick, LlmOkfExtractor, render_document
from llm import FakeLlmClient, LlmError
from stores.memory import InMemoryStore

NOW = datetime(2026, 11, 29, tzinfo=DEFAULT_TZ)

ONTOLOGY = Ontology.from_yaml("""
types:
  term:    { description: A word or phrase with a business meaning }
  article: { description: An article or clause }
relations:
  DEFINES: { description: A passage gives the meaning of a term, from: [article], to: [term] }
  AMENDS:  { description: One document changes another, from: [article], to: [term], requires_actor: human }
""")

P1 = "Điều 5. Định mức chi phí tiếp khách tối đa là 70% ngân sách đã duyệt."
P2 = "Điều 6. Chi phí hội nghị do Ban Tài chính phê duyệt."


def make_doc(texts=(P1, P2), metadata="m1", unit="D1") -> Document:
    passages = [Passage(address=f"pg://finance/{unit}#{i}", text=t, fingerprint=passage_fingerprint(t),
                        section=f"Điều {i + 5}") for i, t in enumerate(texts)]
    version = DocVersion(file="1|abc", metadata=metadata,
                         passages=DocVersion.of_passages([p.fingerprint for p in passages]))
    return Document(address=f"pgdoc://finance/{unit}", scope="finance", unit=unit, shape="assemble",
                    version=version, title="qd211.pdf", passages=passages, metadata={"doc_type": "Quyết định"},
                    access_labels=["internal"])


def found(**payload):
    """A reply for the extraction call: built from whatever schema the extractor sends."""
    return lambda system, prompt, schema: schema.model_validate(payload)


def cand(word, quote, type="term", description="d"):
    return {"word": word, "type": type, "description": description, "quote": quote}


def pick(choice=None, label=None, description=None):
    return ContextPick(choice=choice, new_label=label, new_description=description)


def extractor(*replies):
    fake = FakeLlmClient(list(replies))
    return LlmOkfExtractor(fake, clock=lambda: NOW), fake


def run_extract(ext, doc, changed=None, pinned=None, registry=None, context_only=False):
    changed = {p.fingerprint for p in doc.passages} if changed is None else changed
    return ext.extract(doc, changed, ONTOLOGY, registry or ContextRegistry("finance", []), pinned or [], context_only)


def test_grounds_places_and_assembles():
    doc = make_doc()
    ext, fake = extractor(
        found(candidates=[cand("định mức chi phí tiếp khách", "Định mức chi phí tiếp khách tối đa là 70%"),
                          cand("Ban Tài chính", "Ban Tài chính phê duyệt"),
                          cand("bịa đặt", "câu này không có trong văn bản")]),
        pick(label="Chi phí", description="Expense rules"),
        pick(choice=1))
    c = run_extract(ext, doc)

    assert {x.title for x in c.concepts} == {"định mức chi phí tiếp khách", "Ban Tài chính"}   # the made-up quote is dropped
    assert len(c.contexts) == 1 and c.contexts[0].status == "draft" and c.contexts[0].label == "Chi phí"
    assert {x.context for x in c.concepts} == {c.contexts[0].id}
    assert c.replaces is None and c.access_labels == ["internal"]
    assert len(c.choices) == 2 and all(ch.metadata_version == "m1" for ch in c.choices)
    for concept in c.concepts:
        ev = concept.evidence[0]
        passage = next(p for p in doc.passages if p.fingerprint == ev.passage)
        assert locate(faithful(passage.text), ev.fingerprint, ev.length) == ev.start   # evidence points at real text
        assert ev.unit == "D1" and ev.access_labels == ["internal"]
    assert fake.usage.calls == 3                       # one extraction, two placements
    _, report = validate_contribution(c, ONTOLOGY, {})
    assert report.ok, report.errors


def test_prompt_marks_changed_passages_and_the_schema_follows_the_ontology():
    doc = make_doc()
    ext, fake = extractor(found(candidates=[]))
    run_extract(ext, doc, changed={doc.passages[1].fingerprint},
                pinned=[ContextChoice(passage_fingerprint=doc.passages[0].fingerprint, metadata_version="m1",
                                      word="x", context="ctx", generated=Actorstamp(by="p", at=NOW))])
    prompt = fake.requests[0]["prompt"]
    assert "passage 1 (context only)" in prompt and "passage 2 (extract)" in prompt
    schema = fake.requests[0]["schema"].model_json_schema()
    text = str(schema)
    assert "'term'" in text and "'article'" in text
    assert "DEFINES" in text and "AMENDS" not in text          # a human-only relation is never offered
    assert "AMENDS" not in fake.requests[0]["system"]


def test_a_quote_found_only_in_an_unchanged_passage_is_dropped():
    doc = make_doc()
    p1, p2 = doc.passages
    gone = ContextChoice(passage_fingerprint="vanished", metadata_version="m1", word="w", context="c",
                         generated=Actorstamp(by="p", at=NOW))
    kept = ContextChoice(passage_fingerprint=p1.fingerprint, metadata_version="m1", word="w", context="c",
                         generated=Actorstamp(by="p", at=NOW))
    ext, _ = extractor(found(candidates=[cand("tiếp khách", "Định mức chi phí tiếp khách"),   # lives in unchanged P1
                                         cand("Ban Tài chính", "Ban Tài chính phê duyệt")]),
                       pick(label="Chi phí"))
    c = run_extract(ext, doc, changed={p2.fingerprint}, pinned=[gone, kept])
    assert [x.title for x in c.concepts] == ["Ban Tài chính"]
    assert set(c.replaces) == {p2.fingerprint, "vanished"}     # the changed passage and the one that disappeared


def test_pinned_choices_replay_without_asking_the_llm():
    doc = make_doc()
    ext, _ = extractor(found(candidates=[cand("Ban Tài chính", "Ban Tài chính phê duyệt")]), pick(label="Chi phí"))
    first = run_extract(ext, doc)
    registry = ContextRegistry("finance", first.contexts)

    ext2, fake2 = extractor(found(candidates=[cand("Ban Tài chính", "Ban Tài chính phê duyệt")]))
    p2 = doc.passages[1].fingerprint
    second = run_extract(ext2, doc, changed={p2}, pinned=first.choices, registry=registry)
    assert fake2.usage.calls == 1                      # extraction only: the context comes from the pin
    assert second.concepts[0].id == first.concepts[0].id and second.contexts == []


def test_a_new_metadata_version_reopens_the_choice():
    doc = make_doc(metadata="m2")
    old = ContextChoice(passage_fingerprint=doc.passages[1].fingerprint, metadata_version="m1",
                        word="Ban Tài chính", context="ctx_old", generated=Actorstamp(by="p", at=NOW))
    ext, fake = extractor(found(candidates=[cand("Ban Tài chính", "Ban Tài chính phê duyệt")]), pick(label="Chi phí"))
    c = run_extract(ext, doc, changed={doc.passages[1].fingerprint}, pinned=[old], context_only=True)
    assert fake.usage.calls == 2 and c.concepts[0].context != "ctx_old"
    assert c.choices[0].metadata_version == "m2"


def test_relation_is_grounded_and_attached_to_its_source():
    doc = make_doc(texts=("Điều 7. Tiếp khách là việc đón tiếp đối tác. Mức chi do Ban Tài chính duyệt.",))
    ext, _ = extractor(
        found(candidates=[cand("điều 7", "Điều 7. Tiếp khách là việc đón tiếp đối tác", type="article"),
                          cand("tiếp khách", "Tiếp khách là việc đón tiếp đối tác")],
              relations=[{"source": "Điều 7", "type": "DEFINES", "target": "tiếp khách",
                          "quote": "Tiếp khách là việc đón tiếp đối tác"},
                         {"source": "Điều 7", "type": "DEFINES", "target": "không có",   # unknown endpoint
                          "quote": "Mức chi do Ban Tài chính duyệt"}]),
        pick(label="Chi phí"), pick(choice=1))
    c = run_extract(ext, doc)
    source = next(x for x in c.concepts if x.type == "article")
    target = next(x for x in c.concepts if x.type == "term")
    assert [(r.type, r.target) for r in source.relations] == [("DEFINES", target.id)]
    assert source.relations[0].evidence_ids[0] in {e.id for e in source.evidence}
    _, report = validate_contribution(c, ONTOLOGY, {})
    assert report.ok, report.errors


def test_replaces_for_matches_the_update_planner():
    doc = make_doc()
    p1, p2 = doc.passages
    stamp = Actorstamp(by="p", at=NOW)

    def choice(fp, meta="m1"):
        return ContextChoice(passage_fingerprint=fp, metadata_version=meta, word="w", context="c", generated=stamp)

    cases = {
        "add": [],
        "passages": [choice(p1.fingerprint), choice("vanished")],
        "file": [choice(p1.fingerprint), choice(p2.fingerprint)],
        "metadata": [choice(p1.fingerprint, "old"), choice(p2.fingerprint)],
    }
    for action, pinned in cases.items():
        run_on, replaces = changed_passages(doc, action, pinned)
        assert replaces_for(doc, run_on, pinned, action == "metadata") == replaces, action


def test_an_llm_failure_is_not_swallowed():
    ext, _ = extractor(LlmError("down"))
    with pytest.raises(LlmError):
        run_extract(ext, make_doc())


class StubSource:
    scheme = "pg"
    shape = "assemble"

    def __init__(self, doc):
        self.doc = doc

    def manifest(self, scope, now):
        return {self.doc.unit: self.doc.version}

    def read(self, scope, unit):
        return self.doc

    def next_boundary(self, scope, now):
        return None


def test_full_update_loop_adds_then_replaces_only_what_changed():
    store = InMemoryStore()
    doc = make_doc()
    ext, _ = extractor(
        found(candidates=[cand("định mức chi phí tiếp khách", "Định mức chi phí tiếp khách tối đa là 70%"),
                          cand("Ban Tài chính", "Ban Tài chính phê duyệt")]),
        pick(label="Chi phí"), pick(choice=1))
    result = run_update("finance", StubSource(doc), ext, store, ONTOLOGY, NOW)
    assert result.applied == {"D1": "add"} and not result.rejected
    assert len(store.concepts) == 2 and len(store.pinned("finance", "D1")) == 2

    # Điều 6 is edited. Điều 5 keeps its evidence and its pinned choice.
    new_p2 = "Điều 6. Chi phí hội nghị do Tổng Giám đốc phê duyệt."
    doc2 = make_doc(texts=(P1, new_p2))
    ext2, fake2 = extractor(found(candidates=[cand("Tổng Giám đốc", "Tổng Giám đốc phê duyệt")]),
                            pick(choice=1))
    result2 = run_update("finance", StubSource(doc2), ext2, store, ONTOLOGY, NOW)
    assert result2.applied == {"D1": "passages"} and not result2.rejected
    titles = {c.title for c in store.concepts.values()}
    assert "định mức chi phí tiếp khách" in titles and "Tổng Giám đốc" in titles
    assert "Ban Tài chính" not in titles               # its only evidence was in the replaced passage
    assert len(store.pinned("finance", "D1")) == 2     # the old pin for Điều 6 was replaced, not kept


def test_a_relation_over_its_cardinality_cap_is_dropped_not_the_document():
    ontology = Ontology.from_yaml("""
types: { term: {description: t}, body: {description: b} }
relations:
  APPROVED_BY: { description: a, from: [term], to: [body], max_targets: 1 }
""")
    doc = make_doc(texts=("Mức chi do Ban Tài chính và Tổng Giám đốc duyệt.",))
    ext, _ = extractor(
        found(candidates=[cand("mức chi", "Mức chi"), cand("Ban Tài chính", "Ban Tài chính", type="body"),
                          cand("Tổng Giám đốc", "Tổng Giám đốc", type="body")],
              relations=[{"source": "mức chi", "type": "APPROVED_BY", "target": "Ban Tài chính", "quote": "do Ban Tài chính"},
                         {"source": "mức chi", "type": "APPROVED_BY", "target": "Tổng Giám đốc", "quote": "Tổng Giám đốc duyệt"}]),
        pick(label="Chi phí"), pick(choice=1), pick(choice=1))
    c = ext.extract(doc, {p.fingerprint for p in doc.passages}, ontology, ContextRegistry("finance", []), [], False)
    source = next(x for x in c.concepts if x.title == "mức chi")
    assert len(source.relations) == 1                       # the second target is over the cap of 1
    _, report = validate_contribution(c, ontology, {})
    assert report.ok, report.errors


def test_a_relation_with_the_wrong_direction_is_dropped_not_the_document():
    ontology = Ontology.from_yaml("""
types: { term: {description: t}, body: {description: b} }
relations:
  APPROVED_BY: { description: a, from: [term], to: [body] }
""")
    doc = make_doc(texts=("Mức chi do Ban Tài chính duyệt.",))
    ext, _ = extractor(
        found(candidates=[cand("mức chi", "Mức chi"), cand("Ban Tài chính", "Ban Tài chính", type="body")],
              relations=[{"source": "Ban Tài chính", "type": "APPROVED_BY", "target": "mức chi", "quote": "do Ban Tài chính duyệt"}]),
        pick(label="Chi phí"), pick(choice=1))
    c = ext.extract(doc, {p.fingerprint for p in doc.passages}, ontology, ContextRegistry("finance", []), [], False)
    assert all(not x.relations for x in c.concepts)
    _, report = validate_contribution(c, ontology, {})
    assert report.ok, report.errors


# --- with an embedder ---

ENTERTAINING = "Định mức chi phí tiếp khách tối đa là 70%"


def test_a_new_context_carries_an_embedding_and_the_name_of_the_model():
    embedder = HashEmbedder(64)
    fake = FakeLlmClient([found(candidates=[cand("định mức chi phí tiếp khách", ENTERTAINING, description="Entertaining guests, 70% cap")]),
                          pick(label="Tiếp khách", description="Entertaining guests and clients")])
    ext = LlmOkfExtractor(fake, embedder=embedder, clock=lambda: NOW)
    c = run_extract(ext, make_doc(texts=(P1,)))
    context = c.contexts[0]
    assert context.embedding == embedder.embed(["Tiếp khách. Entertaining guests and clients"])[0]
    assert context.embedding_model == "fake/hash-64"
    # the concept was embedded first, as a stored document, then the new context
    first_two = [call for call in embedder.calls[:2]]
    assert first_two[0] == (["định mức chi phí tiếp khách. Entertaining guests, 70% cap"], "document")
    assert first_two[1][0] == ["Tiếp khách. Entertaining guests and clients"]


def test_the_concept_vector_ranks_the_existing_contexts_before_the_llm_chooses():
    embedder = HashEmbedder(256)

    def context(cid, label, description):
        return Context(id=cid, scope="finance", label=label, description=description, status="stable", created_at=NOW,
                       embedding=embedder.embed([f"{label}. {description}"])[0], embedding_model=embedder.model)

    registry = ContextRegistry("finance", [context("ctx_adv", "Hoàn ứng", "Settling cash advances after a trip"),
                                           context("ctx_ent", "Tiếp khách", "Limits for entertaining guests and clients")])
    fake = FakeLlmClient([found(candidates=[cand("định mức chi phí tiếp khách", ENTERTAINING,
                                                 description="Limit for entertaining guests and clients is 70% of budget")]),
                          pick(choice=1)])
    ext = LlmOkfExtractor(fake, embedder=embedder, clock=lambda: NOW)
    c = run_extract(ext, make_doc(texts=(P1,)), registry=registry)
    topics = fake.requests[1]["prompt"].split("Existing topics:\n")[1]
    assert topics.splitlines()[0].startswith("1. Tiếp khách")             # ranked first, so choice 1 is the right context
    assert c.concepts[0].context == "ctx_ent"
