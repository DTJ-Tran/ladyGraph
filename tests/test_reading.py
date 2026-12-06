"""Reading stage: a flattened entry is written as cohesive prose before extraction, and text in quotation marks becomes User words."""
import json
from datetime import datetime

from core.model import Contribution, Declared, DocVersion, Document, Passage
from core.normalize import faithful, passage_fingerprint
from core.ontology import Ontology
from core.pipeline import run_update
from core.registry import ContextRegistry
from core.validate import validate_contribution
from core.validity import DEFAULT_TZ
from core.words import matches, prepare_question
from embedding import HashEmbedder
from extractors.declared import DeclaredExtractor, DeclaredOrLlm
from extractors.llm_okf import ContextPick, LlmOkfExtractor, render_document
from extractors.reading import MAX_READING_CHARS, Reading, ReadingExtractor, mask_quotes, quoted_spans, quoted_words, unmask_quotes

from llm import FakeLlmClient
from sources.flatten import EntryFlattener, EntryRule, FlatSource
from sources.json import JsonSource, JsonSourceConfig
from stores.memory import InMemoryStore

def raw(text: str) -> Reading:
    """A model answer whose text is `text` as it stands."""
    return Reading(what=text, when=[], leads_to="", related=[])


def reading(text: str) -> Reading:
    """What a model that follows the instructions answers: the quotations of TEXT written as tokens."""
    return raw(mask_quotes(text, quoted_spans(TEXT)))


NOW = datetime(2026, 6, 1, tzinfo=DEFAULT_TZ)
ONTOLOGY = Ontology.from_yaml("""
types:
  routing: { description: A rule that says where a question goes }
  rule:    { description: An obligation or condition }
relations: {}
""")
SCOPE = "it"
UNIT = "routes~r1"

ENTRY = {"routes": [{"id": "r1", "label": "Chi phí tiếp khách", "route": "direct_rag",
                     "markers": ["tiếp khách & chi phí & !hội nghị", "quà tặng"],
                     "note": 'Dùng khi câu hỏi nói về "hạn mức" tiếp khách.'}]}
RULE = {"pointer": "/routes/*", "kind": "routing rule", "id": "id", "title": "label",
        "render": {"markers": "dnf"}, "rewrite": True}


def source(tmp_path, **rule) -> JsonSource:
    (tmp_path / "c.json").write_text(json.dumps(ENTRY, ensure_ascii=False), encoding="utf-8")
    cfg = {"name": "cfg", "scheme": "cfg", "path": "c.json", "rules": [{**RULE, **rule}]}
    return JsonSource(JsonSourceConfig.model_validate(cfg), tmp_path)


def doc(text, *, rewrite=True, declared=None, title="Chi phí tiếp khách", source_name="cfg") -> Document:
    return Document(address=f"cfg://{SCOPE}/r1", scope=SCOPE, unit="r1", shape="map", version=DocVersion(file="f", metadata="m", passages="p"),
                    title=title, rewrite=rewrite, declared=declared, source=source_name,
                    passages=[Passage(address=f"cfg://{SCOPE}/r1#entry", text=text, fingerprint=passage_fingerprint(text), section="routing rule")])


def extract(extractor, d):
    return extractor.extract(d, {p.fingerprint for p in d.passages}, ONTOLOGY, ContextRegistry(SCOPE, []), [], False)


class Inner:
    """Records the Documents it is given, returns no concepts."""
    def __init__(self):
        self.seen: list[Document] = []

    def extract(self, d, changed, ontology, registry, pinned, context_only):
        self.seen.append(d)
        return Contribution(scope=d.scope, unit=d.unit, version=d.version)


# ---------- text in quotation marks ----------

def test_a_marker_rule_is_one_clause_and_the_excluded_term_never_stands_alone():
    text = 'markers: mentions "tiếp khách" and "chi phí" but not "hội nghị"; or mentions "quà tặng"'
    assert quoted_words(text) == ["tiếp khách & chi phí & !hội nghị", "quà tặng"]
    assert quoted_spans(text) == ['"tiếp khách"', '"chi phí"', '"hội nghị"', '"quà tặng"']        # all must survive a rewrite, marks included
    assert matches(prepare_question("chi phí tiếp khách"), "tiếp khách & chi phí & !hội nghị")
    assert not matches(prepare_question("chi phí tiếp khách hội nghị"), "tiếp khách & chi phí & !hội nghị")


def test_other_quoted_text_is_one_word_each_in_any_quotation_style_and_without_repeats():
    text = 'Dùng cho "hạn mức", “định mức” và «ngân sách». Lại "Hạn mức". Mã "x", "a b c d e f g h", "a@b.vn", "---".'
    assert quoted_words(text) == ["hạn mức", "định mức", "ngân sách"]       # one letter, a sentence, a contact detail, no letters: all skipped


def test_a_single_word_or_an_acronym_in_quotation_marks_is_a_word_like_any_other():
    assert quoted_words('Hỏi về "RFC", "TKTT" và "KTNB"; liên hệ "desk@example.com" hoặc "+84 912 345 678".') == ["RFC", "TKTT", "KTNB"]
    assert quoted_words('mentions "RFC"; or mentions "TKTT" but not "đóng"') == ["RFC", "TKTT & !đóng"]


def test_a_clause_with_no_usable_positive_term_is_skipped():
    assert quoted_words('mentions "a"') == []


# ---------- the flag ----------

def test_a_rule_can_ask_for_a_rewrite_and_a_declared_entry_never_does(tmp_path):
    src = source(tmp_path)
    assert src.read(SCOPE, UNIT).rewrite is True and src.read(SCOPE, UNIT).source == "cfg"
    assert source(tmp_path, rewrite=False).read(SCOPE, UNIT).rewrite is False
    declared = source(tmp_path, declare=True, words=["markers"]).read(SCOPE, UNIT)
    assert declared.declared is not None and declared.rewrite is False                  # it is read with no LLM


def test_turning_rewrite_on_reopens_the_unit_but_off_keeps_the_version_hash(tmp_path):
    off, on = source(tmp_path, rewrite=False), source(tmp_path)
    a, b = off.manifest(SCOPE, NOW)[UNIT], on.manifest(SCOPE, NOW)[UNIT]
    assert a.file == b.file and a.metadata != b.metadata                                # the text is unchanged, the guide is not
    plain = FlatSource(name="p", scheme="p", shape="map", load=lambda s: ENTRY,
                       flattener=EntryFlattener([EntryRule.model_validate({**RULE, "rewrite": False})]))
    assert plain.manifest(SCOPE, NOW)[UNIT].metadata == a.metadata                      # hashes of existing indexes do not move


def test_an_entry_that_does_not_rewrite_keeps_exactly_the_metadata_hash_it_had_before_this_stage(tmp_path):
    from core.normalize import fingerprint
    before = json.dumps({"metadata": {"kind": "routing rule"}, "access": [], "from": None, "until": None, "declared": None},
                        sort_keys=True, default=str, ensure_ascii=False)
    assert source(tmp_path, rewrite=False).manifest(SCOPE, NOW)[UNIT].metadata == fingerprint(before)


def test_the_source_makes_no_llm_call_and_reads_the_same_every_time(tmp_path):
    src = source(tmp_path)
    assert src.read(SCOPE, UNIT) == src.read(SCOPE, UNIT) and src.read(SCOPE, UNIT).reading == ""


# ---------- the stage ----------

TEXT = ('markers: mentions "tiếp khách" and "chi phí" but not "hội nghị"; or mentions "quà tặng"\n'
        'note: Dùng khi câu hỏi nói về "hạn mức" tiếp khách.')
GOOD = ('Quy tắc này chuyển câu hỏi về chi phí tiếp khách sang tra cứu tài liệu. Nó áp dụng khi câu hỏi có "tiếp khách" và "chi phí" '
        'nhưng không có "hội nghị", hoặc có "quà tặng", và nói về "hạn mức".')


def test_the_extractor_reads_the_reading_next_to_the_passages_and_the_source_text_is_untouched():
    inner, fake = Inner(), FakeLlmClient([reading(GOOD)])
    extract(ReadingExtractor(inner, fake), doc(TEXT))
    sent = inner.seen[0]
    assert sent.reading == GOOD and [p.text for p in sent.passages] == [TEXT]
    prompt = fake.requests[0]["prompt"]
    assert prompt.startswith("Entry: Chi phí tiếp khách") and "tiếp khách & chi phí" not in prompt
    assert "[[Q1: tiếp khách]]" in prompt and '"' not in prompt                          # the model is never shown a quotation mark
    rendered = render_document(sent, {p.fingerprint for p in sent.passages})
    assert "never quote it" in rendered and rendered.index(GOOD) < rendered.index("=== passage 1")


def test_other_documents_pass_straight_through_with_no_call():
    inner, fake = Inner(), FakeLlmClient([])
    ext = ReadingExtractor(inner, fake)
    extract(ext, doc(TEXT, rewrite=False))
    extract(ext, doc(TEXT, declared=Declared(word="x", keywords=["k"])))
    assert fake.usage.calls == 0 and [d.reading for d in inner.seen] == ["", ""]


def test_a_rewrite_that_drops_a_quoted_term_is_asked_again_once_with_the_missing_terms():
    inner = Inner()
    dropped = GOOD.replace(' nhưng không có "hội nghị"', "")
    fake = FakeLlmClient([reading(dropped), reading(GOOD)])
    extract(ReadingExtractor(inner, fake), doc(TEXT))
    assert inner.seen[0].reading == GOOD and fake.usage.calls == 2
    assert "left out" not in fake.requests[0]["prompt"]
    assert "left out these tokens: [[Q3: hội nghị]]" in fake.requests[1]["prompt"]


def test_a_quote_is_never_rewritten_whatever_the_model_writes_inside_its_token():
    wrote = reading(GOOD).what.replace("[[Q4: quà tặng]]", "[[Q4: Quà Tặng!]]")       # the model changed the case and added a mark
    inner, fake = Inner(), FakeLlmClient([raw(wrote)])
    extract(ReadingExtractor(inner, fake), doc(TEXT))
    assert fake.usage.calls == 1 and inner.seen[0].reading == GOOD                           # the original is put back, letter for letter
    assert '"quà tặng"' in inner.seen[0].reading and "Quà" not in inner.seen[0].reading


def test_a_term_written_without_its_token_or_a_token_with_no_original_is_refused_and_then_dropped():
    written = reading(GOOD).what.replace("[[Q4: quà tặng]]", '"quà tặng"')            # the quote written out by the model
    wrong = reading(GOOD).what.replace("[[Q4: quà tặng]]", "[[Q9: quà tặng]]")      # a token that stands for nothing
    for bad in (written, wrong):
        inner, fake = Inner(), FakeLlmClient([raw(bad), reading(GOOD)])
        extract(ReadingExtractor(inner, fake), doc(TEXT))
        assert fake.usage.calls == 2 and inner.seen[0].reading == GOOD                       # asked again, then the exact one is taken
        inner = Inner()
        extract(ReadingExtractor(inner, FakeLlmClient([raw(bad), raw(bad)])), doc(TEXT))
        assert inner.seen[0].reading == ""


def test_masking_and_unmasking_are_exact_and_give_back_what_is_missing():
    spans = quoted_spans('a "Một" b “hai” c «ba»')
    masked = mask_quotes('a "Một" b “hai” c «ba»', spans)
    assert masked == "a [[Q1: Một]] b [[Q2: hai]] c [[Q3: ba]]"
    assert unmask_quotes("x [[Q3: BA]] y [[Q1]] z [[Q2: whatever]]", spans) == ('x «ba» y "Một" z “hai”', [])
    assert unmask_quotes("[[Q1: Một]]", spans)[1] == ["[[Q2: hai]]", "[[Q3: ba]]"]
    assert unmask_quotes("[[Q7: x]]", spans)[0] == "" and unmask_quotes("no quotes", [])[1] == []


def test_the_user_words_are_the_quotes_as_the_person_wrote_them_even_when_the_reading_is_dropped():
    d, out, _ = run(TEXT, [raw("thiếu"), raw("thiếu"),
                           candidates(("chi phí tiếp khách", 'mentions "tiếp khách" and "chi phí" but not "hội nghị"')),
                           ContextPick(choice=None, new_label="Chi phí", new_description="Chi phí")])
    assert [w.text for c in out.concepts for w in c.words if w.kind == "user"] == ["tiếp khách & chi phí & !hội nghị", "quà tặng", "hạn mức"]


def padded() -> Reading:
    """Every quote token present and every field full, so only the length of the stitched text is wrong."""
    r = reading(GOOD)
    return Reading(what=r.what, when=["x" * 320] * 4, leads_to="y" * 320, related=["z" * 320] * 4)


def test_the_fields_are_stitched_in_a_fixed_order_into_one_block_and_empty_ones_leave_no_gap():
    r = Reading(what="Quy tắc A.", when=["Khi B.", "  ", "Khi C."], leads_to="Dẫn tới D.", related=["E liên quan F."])
    assert r.text == "Quy tắc A. Khi B. Khi C. Dẫn tới D. E liên quan F."
    assert Reading(what="Chỉ có A.", when=[], leads_to="", related=[]).text == "Chỉ có A."


def test_a_long_field_is_refused_by_the_schema_and_a_stitched_text_over_the_cap_is_dropped():
    import pytest
    with pytest.raises(ValueError):
        Reading(what="x" * 321, when=[], leads_to="", related=[])
    assert len(padded().text) > MAX_READING_CHARS


def test_two_bad_rewrites_or_a_failed_call_leave_the_entry_to_be_extracted_from_its_passages_alone():
    for replies in ([reading("Chỉ nói chung chung."), reading("Vẫn thiếu.")], [RuntimeError("503")],
                    [padded(), padded()]):
        inner = Inner()
        extract(ReadingExtractor(inner, FakeLlmClient(replies)), doc(TEXT))
        assert inner.seen[0].reading == "" and [p.text for p in inner.seen[0].passages] == [TEXT]


def test_the_same_entry_is_written_once_and_a_failure_is_not_remembered():
    inner, fake = Inner(), FakeLlmClient([reading(GOOD)])
    ext = ReadingExtractor(inner, fake)
    extract(ext, doc(TEXT))
    extract(ext, doc(TEXT))
    assert fake.usage.calls == 1 and inner.seen[1].reading == GOOD
    failing = ReadingExtractor(Inner(), FakeLlmClient([RuntimeError("503"), reading(GOOD)]))
    extract(failing, doc(TEXT))
    assert extract(failing, doc(TEXT)) is not None and failing.llm.usage.calls == 2     # asked again, not stuck with the failure


# ---------- through the real extractor ----------

def candidates(*pairs):
    return lambda system, prompt, schema: schema.model_validate({"candidates": [
        {"word": w, "type": "routing", "description": "d", "quote": q} for w, q in pairs]})


def run(doc_text, replies):
    fake = FakeLlmClient(replies)
    inner = LlmOkfExtractor(fake, embedder=HashEmbedder(64), clock=lambda: NOW)
    d = doc(doc_text)
    out = extract(ReadingExtractor(inner, fake, clock=lambda: NOW), d)
    return d, out, fake


def test_quoted_words_become_human_user_words_on_the_nearest_concept_and_search_matches_them():
    d, out, _ = run(TEXT, [reading(GOOD),
                           candidates(("chi phí tiếp khách", 'mentions "tiếp khách" and "chi phí" but not "hội nghị"'),
                                      ("hạn mức", 'Dùng khi câu hỏi nói về "hạn mức" tiếp khách')),
                           ContextPick(choice=None, new_label="Chi phí", new_description="Chi phí"), ContextPick(choice=1)])
    by = {c.title: c for c in out.concepts}
    users = {t: [w for w in c.words if w.kind == "user"] for t, c in by.items()}
    assert [w.text for w in users["chi phí tiếp khách"]] == ["tiếp khách & chi phí & !hội nghị", "quà tặng"]
    assert [w.text for w in users["hạn mức"]] == []                          # a plain "hạn mức" is the concept's own word: not repeated
    assert all(w.generated.by == "human:cfg" for ws in users.values() for w in ws)
    assert matches(prepare_question("quà tặng cho đối tác"), users["chi phí tiếp khách"][1].text)
    clean, report = validate_contribution(out, ONTOLOGY, {})
    assert report.errors == [] and clean.concepts                            # human-stamped User words are accepted


def test_a_quote_copied_from_the_reading_is_not_evidence_only_the_passages_are():
    d, out, _ = run(TEXT, [reading(GOOD),
                           candidates(("chuyển câu hỏi", "chuyển câu hỏi về chi phí tiếp khách sang tra cứu tài liệu"),
                                      ("hạn mức", 'Dùng khi câu hỏi nói về "hạn mức" tiếp khách')),
                           ContextPick(choice=None, new_label="Chi phí", new_description="Chi phí")])
    assert [c.title for c in out.concepts] == ["hạn mức"]                    # the first quote is in the reading, not in a passage
    e = out.concepts[0].evidence[0]
    assert faithful(d.passages[0].text)[e.start:e.start + e.length] == 'Dùng khi câu hỏi nói về "hạn mức" tiếp khách'


def test_an_entry_with_no_concept_gets_no_words_and_a_failed_reading_still_extracts():
    d, out, _ = run(TEXT, [reading("thiếu"), reading("thiếu"), candidates()])
    assert out.concepts == []


# ---------- through the update loop ----------

def test_an_unchanged_entry_costs_no_call_on_the_second_run(tmp_path):
    src = source(tmp_path)
    fake = FakeLlmClient([reading(GOOD),
                          candidates(("chi phí tiếp khách", 'mentions "tiếp khách" and "chi phí" but not "hội nghị"')),
                          ContextPick(choice=None, new_label="Chi phí", new_description="Chi phí")])
    extractor = DeclaredOrLlm(DeclaredExtractor(embedder=HashEmbedder(64), clock=lambda: NOW),
                              ReadingExtractor(LlmOkfExtractor(fake, embedder=HashEmbedder(64), clock=lambda: NOW), fake, clock=lambda: NOW))
    store = InMemoryStore()
    first = run_update(SCOPE, src, extractor, store, ONTOLOGY, NOW)
    assert first.applied and not first.rejected and fake.usage.calls == 3
    run_update(SCOPE, src, extractor, store, ONTOLOGY, NOW)
    assert fake.usage.calls == 3
    concept = store.concepts_in(SCOPE)[0]
    assert [w.text for w in concept.words if w.kind == "user"] == ["tiếp khách & chi phí & !hội nghị", "quà tặng"]
