"""Declared concepts: config entries become concepts with their keywords as User words, with no LLM, and search finds them."""
import json
from datetime import datetime

import pytest

from core.model import Actorstamp, Context, Declared, Document, Passage
from core.normalize import passage_fingerprint
from core.ontology import Ontology
from core.pipeline import run_update
from core.query import Query
from core.registry import ContextRegistry
from core.validate import validate_contribution
from core.validity import DEFAULT_TZ
from core.words import matches, prepare_question, split_clause
from decision.base import OTHER, Pick
from embedding import HashEmbedder
from extractors.declared import DeclaredExtractor, DeclaredOrLlm
from extractors.llm_okf import ContextPick, LlmOkfExtractor
from llm import FakeLlmClient
from retrieval import SearchConfig, Searcher
from sources.auto import AutoConfig
from sources.json import JsonSource, JsonSourceConfig
from sources.resolver import SourceResolver
from stores.memory import InMemoryStore

NOW = datetime(2026, 6, 1, tzinfo=DEFAULT_TZ)
ONTOLOGY = Ontology.from_yaml("""
types:
  routing: { description: A rule that says where a question goes }
  term:    { description: A word with a defined meaning }
  rule:    { description: An obligation or condition }
relations: {}
""")

ROLE = ("You are the assistant for change management questions of the IT department.\n"
        "Stay inside this domain and name the document you rely on.")
BLUEPRINT = {"config": {
    "prompt_blocks": [{"id": "role", "title": "Role and scope", "kind": "public", "text": ROLE}],
    "blueprint": {
        "retrieval_mode": "policy_qa", "max_documents": 3,
        "query_route_rules": [
            {"id": "r1", "label": "Change requests", "route": "direct_rag",
             "markers": ["hồ sơ rfc", "change request", "rollback & change", "!cancel"],
             "metadata_filters": {"group": ["Change policy"]}}],
        "glossary": [{"term": "RFC", "aliases": ["request for change"], "note": "RFC means request for change"}],
        "metadata_schema": {"optional_fields": [
            {"id": "group", "label": "Document group", "type": "select", "required": False,
             "options": ["Change policy", "Incident policy"]}]}}}}


def source(tmp_path, blueprint=BLUEPRINT, **auto) -> JsonSource:
    (tmp_path / "bp.json").write_text(json.dumps(blueprint, ensure_ascii=False), encoding="utf-8")
    cfg = {"name": "bp", "scheme": "bp", "path": "bp.json", "auto": {"types": {"query route rules": "routing"}, **auto}}
    return JsonSource(JsonSourceConfig.model_validate(cfg), tmp_path)


# ---------- the word matcher ----------

def hit(question, clause):
    return matches(prepare_question(question), clause)


def test_a_word_matches_whole_words_without_accents_or_case():
    assert hit("Cho tôi HỒ SƠ RFC của thay đổi", "hồ sơ rfc") and hit("cho toi ho so rfc", "hồ sơ rfc")
    assert not hit("the rfcs are late", "rfc")                          # whole words only
    assert hit("what is DP?", "DP") and not hit("what is x?", "x")      # a one-character term never matches


def test_a_code_is_never_cut_whatever_its_spacing():
    assert hit("mẫu PL01B là gì?", "pl01 b") and hit("mẫu PL01 B là gì?", "pl01b")            # a form code and its variant letter
    assert hit("mẫu PL01B", "PL01B") and hit("mẫu pl01 b", "PL01 B")
    assert hit("xem QT-IT-007", "qt.it.007") and hit("xem QT.IT.007", "qt-it-007")             # dotted codes
    assert hit("biểu mẫu PL01 QT.IT.007", "pl01 qt.it.007")                                   # a form of a document stays one keyword
    assert not hit("mẫu PL01 quy định", "pl01b") and not hit("mẫu PL02B", "pl01 b")            # no false join
    assert not hit("mẫu PL01quy", "pl01 quy") and hit("mẫu PL01 quy", "pl01 quy")               # only a single variant letter joins
    assert split_clause("PL01 B & !x") == (("pl01b",), ("x",))


def test_a_clause_follows_the_routing_syntax():
    assert hit("rollback of the change", "rollback & change")
    assert not hit("rollback only", "rollback & change")
    assert not hit("cancel the change", "change & !cancel") and hit("approve the change", "change & !cancel")
    assert not hit("anything", "!cancel") and not hit("anything", "")  # no positive term, never a match
    assert split_clause("a & !b") == (("a",), ("b",))


# ---------- declaring entries ----------

def test_entries_with_a_title_and_keywords_are_declared_and_prose_is_not(tmp_path):
    src = source(tmp_path)
    docs = {u: src.read("it", u) for u in src.manifest("it", NOW)}
    declared = {u: d.declared for u, d in docs.items() if d.declared}
    assert sorted(declared) == ["glossary~rfc", "optional_fields~group", "query_route_rules~r1"]
    assert docs["prompt_blocks~role"].declared is None                  # prose: the LLM reads it
    rule = declared["query_route_rules~r1"]
    assert (rule.word, rule.kind, rule.type, rule.source) == ("Change requests", "query route rules", "routing", "bp")
    assert rule.keywords == ["hồ sơ rfc", "change request", "rollback & change", "!cancel", "Change policy"]
    assert declared["glossary~rfc"].facts == ["note: RFC means request for change"]


def test_an_entry_is_declared_only_with_keywords_and_without_prose_to_read(tmp_path):
    prose = "This overview explains how every change moves from request to approval and then to release."
    bp = {"items": [
        {"id": "plain", "title": "Escalation", "note": "Hand the question to the desk"},                       # a title, no keywords
        {"id": "mixed", "title": "Change overview", "tags": ["change", "policy"], "text": prose},               # keywords and prose
        {"id": "both", "title": "Change tags", "tags": ["change", "policy"], "note": "A short remark"}]}         # keywords, no prose
    src = source(tmp_path, bp)
    declared = {u: src.read("it", u).declared is not None for u in src.manifest("it", NOW)}
    assert declared == {"items~plain": False, "items~mixed": False, "items~both": True}


def test_declare_can_be_switched_off(tmp_path):
    src = source(tmp_path, declare=False)
    assert all(src.read("it", u).declared is None for u in src.manifest("it", NOW))


def test_explicit_rules_can_declare_too(tmp_path):
    (tmp_path / "bp.json").write_text(json.dumps({"terms": [{"name": "SLA", "synonyms": ["service level"], "note": "x"}]}),
                                      encoding="utf-8")
    cfg = {"name": "t", "scheme": "t", "path": "bp.json", "rules": [
        {"pointer": "/terms/*", "kind": "term", "id": "name", "title": "name", "words": ["synonyms"], "declare": True,
         "concept_type": "term"}]}
    doc = JsonSource(JsonSourceConfig.model_validate(cfg), tmp_path).read("s", "terms~sla")
    assert doc.declared == Declared(word="SLA", kind="term", type="term", keywords=["service level"],
                                    facts=["note: x"], source="t")


# ---------- the extractor ----------

def declared_doc(**over) -> Document:
    text = "label: Change requests\nmarkers: hồ sơ rfc; change request"
    passage = Passage(address="bp://it/rules~r1#entry", text=text, fingerprint=passage_fingerprint(text), section="rules")
    d = Declared(word="Change requests", kind="query route rules", type="routing", source="bp",
                 keywords=["hồ sơ rfc", "change request", "rollback & change", "!cancel"], facts=["group: Change policy"])
    base = dict(address="bp://it/rules~r1", scope="it", unit="rules~r1", shape="map", title="Change requests",
                passages=[passage], version={"file": "f", "metadata": "m", "passages": "p"}, declared=d,
                access_labels=["internal"])
    return Document(**{**base, **over})


def extract(doc=None, registry=None, embedder=None, **kw):
    ext = DeclaredExtractor(embedder=embedder, clock=lambda: NOW, **kw)
    doc = doc or declared_doc()
    return ext.extract(doc, {p.fingerprint for p in doc.passages}, ONTOLOGY, registry or ContextRegistry("it", []), [], False)


def test_one_valid_concept_from_a_declared_entry():
    c = extract()
    cleaned, report = validate_contribution(c, ONTOLOGY, {})
    assert report.ok and not report.warnings
    (concept,) = cleaned.concepts
    assert (concept.title, concept.type) == ("Change requests", "routing")
    assert concept.words[0].kind == "document" and concept.words[0].generated.by == "process:declared/1"
    users = [w for w in concept.words if w.kind == "user"]
    assert [w.text for w in users] == ["hồ sơ rfc", "change request", "rollback & change"]   # "!cancel" never matches: dropped
    assert {w.generated.by for w in users} == {"human:bp"}                                  # a person declared them
    assert concept.description == "group: Change policy. Related words: hồ sơ rfc; change request; rollback change"
    (e,) = concept.evidence
    assert e.resource == "bp://it/rules~r1#entry" and e.access_labels == ["internal"] and (e.start, e.length) == (7, 15)
    assert [x.label for x in cleaned.contexts] == ["Query route rules"] and concept.context == cleaned.contexts[0].id


def test_the_ids_are_stable_and_an_existing_context_is_reused():
    first, second = extract(), extract()
    assert first.concepts[0].id == second.concepts[0].id and first.concepts[0].evidence[0].id == second.concepts[0].evidence[0].id
    existing = Context(id="ctx_existing", scope="it", label="query route rules", created_at=NOW)
    again = extract(registry=ContextRegistry("it", [existing]))
    assert again.concepts[0].context == "ctx_existing" and again.contexts == []


def test_the_type_falls_back_to_term_then_to_the_first_type():
    plain = declared_doc(declared=declared_doc().declared.model_copy(update={"type": "", "kind": "other"}))
    assert extract(plain).concepts[0].type == "term"
    assert extract(plain, types={"other": "rule"}).concepts[0].type == "rule"
    only = Ontology.from_yaml("types:\n  thing: { description: x }\nrelations: {}")
    ext = DeclaredExtractor(clock=lambda: NOW)
    doc = plain
    assert ext.extract(doc, {p.fingerprint for p in doc.passages}, only, ContextRegistry("it", []), [], False).concepts[0].type == "thing"


def test_nothing_is_made_without_a_declaration_or_without_the_name_in_the_text():
    assert extract(declared_doc(declared=None)).concepts == []
    wrong = declared_doc(declared=declared_doc().declared.model_copy(update={"word": "Not in the passage"}))
    assert extract(wrong).concepts == []


def test_the_vector_is_set_when_there_is_an_embedder():
    e = HashEmbedder(64)
    c = extract(embedder=e)
    assert c.concepts[0].embedding_model == e.model and len(c.concepts[0].embedding) == 64
    assert c.contexts[0].embedding_model == e.model


# ---------- through the update loop: no LLM for declared entries ----------

def build(tmp_path, llm_replies=()):
    src = source(tmp_path)
    fake = FakeLlmClient(list(llm_replies))
    extractor = DeclaredOrLlm(DeclaredExtractor(embedder=HashEmbedder(128), clock=lambda: NOW),
                              LlmOkfExtractor(fake, embedder=HashEmbedder(128), clock=lambda: NOW))
    store = InMemoryStore()
    return src, store, extractor, fake


ROLE_REPLIES = [
    lambda system, prompt, schema: schema.model_validate({"candidates": [
        {"word": "change management", "type": "rule", "description": "Questions about change management.",
         "quote": "change management questions"}]}),
    ContextPick(choice=None, new_label="Assistant scope", new_description="What the assistant covers"),
]


def test_declared_entries_cost_no_llm_calls_and_prose_still_uses_it(tmp_path):
    src, store, extractor, fake = build(tmp_path, ROLE_REPLIES)
    result = run_update("it", src, extractor, store, ONTOLOGY, NOW)
    assert not result.rejected and sorted(result.applied) == [
        "glossary~rfc", "optional_fields~group", "prompt_blocks~role", "query_route_rules~r1"]
    assert fake.usage.calls == 2                                        # the prose entry only: extraction and placement
    titles = {c.title for c in store.concepts.values()}
    assert {"Change requests", "RFC", "Document group", "change management"} == titles
    again = run_update("it", src, extractor, store, ONTOLOGY, NOW)
    assert again.applied == {} and fake.usage.calls == 2


def test_a_changed_keyword_updates_the_concept_without_the_llm(tmp_path):
    src, store, extractor, fake = build(tmp_path, ROLE_REPLIES)
    run_update("it", src, extractor, store, ONTOLOGY, NOW)
    changed = json.loads(json.dumps(BLUEPRINT))
    changed["config"]["blueprint"]["query_route_rules"][0]["markers"].append("phiếu thay đổi")
    (tmp_path / "bp.json").write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    result = run_update("it", src, extractor, store, ONTOLOGY, NOW)
    assert result.applied == {"query_route_rules~r1": "file"} and fake.usage.calls == 2
    rule = next(c for c in store.concepts.values() if c.title == "Change requests")
    assert "phiếu thay đổi" in [w.text for w in rule.words]


# ---------- search finds a concept by its declared words ----------

class SilentDecider:
    """A decider that never recognizes anything, so only the declared words can find a concept."""
    model = "test/silent"

    def pick(self, text, options, *, allow_other=True, instructions=""):
        probabilities = {o.key: 0.0 for o in options}
        probabilities[OTHER] = 1.0
        return Pick(None, probabilities, 1.0)

    async def apick(self, text, options, **kwargs):
        return self.pick(text, options, **kwargs)


def search(src, store, text, **config):
    searcher = Searcher(store, SilentDecider(), HashEmbedder(128), ontology=ONTOLOGY,
                        resolvers={"bp": SourceResolver(src)}, config=SearchConfig(**config) if config else None)
    hits = searcher.search(Query(scope="it", text=text, resolve=True, hops=0))
    return searcher, hits


def test_a_question_with_a_declared_word_finds_the_concept_whatever_the_decider_says(tmp_path):
    src, store, extractor, _ = build(tmp_path, ROLE_REPLIES)
    run_update("it", src, extractor, store, ONTOLOGY, NOW)
    searcher, hits = search(src, store, "Cho tôi biết về hồ sơ RFC thì tìm ở đâu?")
    assert [h.score for h in hits] == [0.9] and hits[0].path[1] == "word:hồ sơ rfc"             # a keyword the extractor never saw
    assert hits[0].resolution == "confirmed" and hits[0].content == "Change requests"          # resolved to the live text
    assert searcher.last_stats.word_matches and list(searcher.last_stats.word_matches.values()) == ["hồ sơ rfc"]


def test_the_clause_syntax_and_a_missing_word_decide_what_matches(tmp_path):
    src, store, extractor, _ = build(tmp_path, ROLE_REPLIES)
    run_update("it", src, extractor, store, ONTOLOGY, NOW)
    assert search(src, store, "how do I rollback this change")[1][0].path[1] == "word:rollback & change"
    assert search(src, store, "what is the weather")[1] == []                                   # no word, and the decider says none
    assert search(src, store, "tell me about request for change")[1][0].path[1] == "word:request for change"   # a glossary alias


def test_word_matching_can_be_switched_off(tmp_path):
    src, store, extractor, _ = build(tmp_path, ROLE_REPLIES)
    run_update("it", src, extractor, store, ONTOLOGY, NOW)
    assert search(src, store, "hồ sơ rfc", word_match=False)[1] == []


def test_llm_made_concepts_have_no_user_words_so_search_is_unchanged(tmp_path):
    src, store, extractor, _ = build(tmp_path, ROLE_REPLIES)
    run_update("it", src, extractor, store, ONTOLOGY, NOW)
    llm_made = next(c for c in store.concepts.values() if c.title == "change management")
    assert {w.kind for w in llm_made.words} == {"document"}
    assert search(src, store, "change management")[0].last_stats.word_matches == {}


# ---------- a contact detail is context, never a concept ----------

def test_a_contact_detail_alone_is_not_a_concept_but_a_sentence_around_it_is():
    from core.redaction import only_contact_detail
    for alone in ("[email]", "call [phone]", "desk@example.com", "+84 912 345 678", "tel 0912345678"):
        assert only_contact_detail(alone), alone
    for sentence in ("contact the desk at desk@example.com", "contact the desk at [email]", "hãy liên hệ: x@y.vn"):
        assert not only_contact_detail(sentence), sentence
    text = "Khi chưa có câu trả lời, hãy liên hệ: desk@example.com"
    doc = Document(address="cfg://it/p", scope="it", unit="p", shape="map", title="Role",
                   passages=[Passage(address="cfg://it/p#entry", text=text, fingerprint=passage_fingerprint(text))],
                   version={"file": "f", "metadata": "m", "passages": "p"})

    def found(*candidates):
        return lambda system, prompt, schema: schema.model_validate({"candidates": [
            {"word": w, "type": "term", "description": "d", "quote": q} for w, q in candidates]})

    fake = FakeLlmClient([found(("email", "desk@example.com"), ("desk@example.com", "hãy liên hệ: desk@example.com"),
                                ("liên hệ", "hãy liên hệ: desk@example.com")),
                          ContextPick(choice=None, new_label="Contact", new_description="Who to contact")])
    ext = LlmOkfExtractor(fake, clock=lambda: NOW)
    out = ext.extract(doc, {p.fingerprint for p in doc.passages}, ONTOLOGY, ContextRegistry("it", []), [], False)
    assert [c.title for c in out.concepts] == ["liên hệ"]               # the sentence is a concept; the address alone is not


# ---------- the sentence that holds a contact detail is evidence for the larger concept ----------

def test_contact_sentences_are_found_in_the_normalized_text():
    from core.redaction import contact_sentences
    text = "Bạn là trợ lý. Phạm vi: chỉ miền này. Khi chưa có câu trả lời, hãy liên hệ: desk@example.com hoặc +84 912 345 678. Cảm ơn."
    assert [text[a:b] for a, b in contact_sentences(text)] == [
        "Khi chưa có câu trả lời, hãy liên hệ: desk@example.com hoặc +84 912 345 678."]      # two details, one sentence
    assert contact_sentences("Nothing to contact here.") == []
    assert [("only [email]"[a:b]) for a, b in contact_sentences("only [email]")] == ["only [email]"]   # a mask counts
    assert len(contact_sentences("Write to a@b.co. Or call 0912345678 today.")) == 2


def contact_doc(text, passages=None):
    texts = passages or [text]
    ps = [Passage(address=f"cfg://it/p#{i}", text=t, fingerprint=passage_fingerprint(t)) for i, t in enumerate(texts)]
    return Document(address="cfg://it/p", scope="it", unit="p", shape="map", title="Role", passages=ps,
                    version={"file": "f", "metadata": "m", "passages": "p"})


def extract_with(doc, *candidates, embedder=None):
    cands = [{"word": w, "type": "term", "description": "d", "quote": q} for w, q in candidates]
    replies = [lambda system, prompt, schema: schema.model_validate({"candidates": cands}),
               ContextPick(choice=None, new_label="Scope", new_description="What the assistant covers")]
    replies += [ContextPick(choice=1)] * 6
    ext = LlmOkfExtractor(FakeLlmClient(replies), embedder=embedder, clock=lambda: NOW)
    return ext.extract(doc, {p.fingerprint for p in doc.passages}, ONTOLOGY, ContextRegistry("it", []), [], False)


def spans(concept, doc):
    from core.normalize import faithful
    by_fp = {p.fingerprint: faithful(p.text) for p in doc.passages}
    return [by_fp[e.passage][e.start:e.start + e.length] for e in concept.evidence]


ROLE_TEXT = ("Bạn là Trợ lý của Phòng Dự án. Phạm vi: chỉ trả lời câu hỏi thuộc nghiệp vụ của miền. "
             "Khi chưa có câu trả lời, hãy liên hệ: desk@example.com.")
CONTACT = "Khi chưa có câu trả lời, hãy liên hệ: desk@example.com."


def test_the_contact_sentence_becomes_evidence_of_the_concept_it_elaborates_not_a_concept():
    doc = contact_doc(ROLE_TEXT)
    out = extract_with(doc, ("Trợ lý", "Bạn là Trợ lý của Phòng Dự án"),
                       ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền"),
                       ("email", "desk@example.com"))
    by_title = {c.title: c for c in out.concepts}
    assert sorted(by_title) == ["Trợ lý", "phạm vi nghiệp vụ"]                          # no concept for the address
    assert spans(by_title["Trợ lý"], doc) == ["Bạn là Trợ lý của Phòng Dự án"]
    assert spans(by_title["phạm vi nghiệp vụ"], doc) == ["chỉ trả lời câu hỏi thuộc nghiệp vụ của miền", CONTACT]
    assert validate_contribution(out, ONTOLOGY, {})[1].ok                                 # and the contribution is valid


def test_a_concept_after_the_contact_hosts_it_when_none_comes_before():
    doc = contact_doc("Liên hệ desk@example.com khi cần. Phạm vi: chỉ trả lời câu hỏi thuộc nghiệp vụ của miền.")
    out = extract_with(doc, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền"))
    assert spans(out.concepts[0], doc) == ["chỉ trả lời câu hỏi thuộc nghiệp vụ của miền", "Liên hệ desk@example.com khi cần."]


def test_a_concept_before_the_contact_wins_over_a_closer_one_after_it():
    text = ("Phạm vi: chỉ trả lời câu hỏi thuộc nghiệp vụ của miền. Một câu đệm khá dài ở giữa để kéo giãn khoảng cách giữa các câu. "
            "Liên hệ desk@example.com khi cần. Trợ lý hỗ trợ cán bộ.")
    doc = contact_doc(text)
    out = extract_with(doc, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền"),
                       ("trợ lý", "Trợ lý hỗ trợ cán bộ"))
    by_title = {c.title: c for c in out.concepts}
    assert len(by_title["phạm vi nghiệp vụ"].evidence) == 2 and len(by_title["trợ lý"].evidence) == 1   # a sentence continues the one above


def test_a_concept_that_already_quotes_the_contact_sentence_is_not_given_it_twice():
    doc = contact_doc(ROLE_TEXT)
    out = extract_with(doc, ("liên hệ khi chưa có câu trả lời", CONTACT))
    assert len(out.concepts) == 1 and len(out.concepts[0].evidence) == 1


def test_a_contact_with_no_concept_in_its_passage_is_left_alone():
    doc = contact_doc("Liên hệ desk@example.com khi cần.")
    assert extract_with(doc, ("email", "desk@example.com")).concepts == []
    other = contact_doc("", passages=["Phạm vi: chỉ trả lời câu hỏi thuộc nghiệp vụ của miền.", "Liên hệ desk@example.com khi cần."])
    out = extract_with(other, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền"))
    assert len(out.concepts[0].evidence) == 1                                        # another passage is not its context


def test_search_returns_the_contact_evidence_when_it_is_asked_for_more_than_one_pointer():
    doc = contact_doc(ROLE_TEXT)
    out = extract_with(doc, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền"))
    store = InMemoryStore()
    store.apply(out)

    class Prefer:
        model = "test/prefer"

        def pick(self, text, options, *, allow_other=True, instructions=""):
            p = {o.key: (0.9 if o.label in ("phạm vi nghiệp vụ", "Scope") else 0.0) for o in options}
            p[OTHER] = 0.1
            return Pick(max(p, key=p.get) if max(p, key=p.get) != OTHER else None, p, 0.9)

        async def apick(self, text, options, **kwargs):
            return self.pick(text, options, **kwargs)

    def hits(**config):
        searcher = Searcher(store, Prefer(), HashEmbedder(64), config=SearchConfig(**config) if config else None)
        return searcher.search(Query(scope="it", text="liên hệ ai khi chưa có câu trả lời", hops=0))

    assert len(hits()) == 1
    both = hits(max_evidence=2)
    assert len(both) == 2 and {h.evidence_id for h in both} == {e.id for e in out.concepts[0].evidence}


# ---------- the note that lets a question about the contact reach its host ----------

def test_the_host_gets_a_fixed_note_and_nothing_from_the_source():
    from extractors.llm_okf import CONTACT_NOTE
    doc = contact_doc(ROLE_TEXT)
    out = extract_with(doc, ("Trợ lý", "Bạn là Trợ lý của Phòng Dự án"),
                       ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền"))
    by_title = {c.title: c for c in out.concepts}
    host, other = by_title["phạm vi nghiệp vụ"], by_title["Trợ lý"]
    assert host.description.endswith(CONTACT_NOTE) and CONTACT_NOTE not in other.description   # only the host, only once
    assert "desk@example.com" not in host.description and "Khi chưa có câu trả lời" not in host.description   # no source text


def test_the_vector_is_rebuilt_from_the_noted_description_and_moves_toward_a_contact_question():
    from embedding import cosine
    from extractors.llm_okf import CONTACT_NOTE
    e = HashEmbedder(256)
    doc = contact_doc(ROLE_TEXT)
    host = next(c for c in extract_with(doc, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền"), embedder=e).concepts)
    assert host.embedding == e.embed([f"{host.title}. {host.description}"], kind="document")[0] and host.embedding_model == e.model
    plain = e.embed([f"{host.title}. {host.description.replace(CONTACT_NOTE, '').strip()}"], kind="document")[0]
    question = e.embed(["who to contact with an e-mail address"], kind="query")[0]
    assert cosine(question, host.embedding) > cosine(question, plain)                  # the note takes part in ranking


def test_two_contact_sentences_for_one_concept_give_it_one_note():
    from extractors.llm_okf import CONTACT_NOTE
    doc = contact_doc("Phạm vi: chỉ trả lời câu hỏi thuộc nghiệp vụ của miền. Liên hệ desk@example.com khi cần. "
                      "Hoặc gọi 0912 345 678 để được hỗ trợ.")
    host = extract_with(doc, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền")).concepts[0]
    assert len(host.evidence) == 3 and host.description.count(CONTACT_NOTE) == 1


def test_no_note_without_new_evidence_or_without_an_embedder():
    from extractors.llm_okf import CONTACT_NOTE
    doc = contact_doc(ROLE_TEXT)
    quoting = extract_with(doc, ("liên hệ khi chưa có câu trả lời", CONTACT)).concepts[0]
    assert CONTACT_NOTE not in quoting.description                                      # it already quotes the sentence itself
    no_contact = contact_doc("Phạm vi: chỉ trả lời câu hỏi thuộc nghiệp vụ của miền.")
    assert CONTACT_NOTE not in extract_with(no_contact, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền")).concepts[0].description
    noted = extract_with(doc, ("phạm vi nghiệp vụ", "chỉ trả lời câu hỏi thuộc nghiệp vụ của miền")).concepts[0]   # no embedder: still noted
    assert CONTACT_NOTE in noted.description and noted.embedding is None
