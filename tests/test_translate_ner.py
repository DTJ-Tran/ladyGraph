"""`translate_ner`: concepts found in a translation, grounded in the original. Every model is a fake: translations and quotes are scripted."""
import pytest
from pydantic import ValidationError

from ladygraph.core.model import DocVersion, Document, Passage
from ladygraph.core.normalize import faithful, passage_fingerprint
from ladygraph.core.ontology import Ontology
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.validate import validate_contribution
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.translate_ner import TranslateNerExtractor
from ladygraph.extractors.build import ENV_FLAG, build_extractor
from ladygraph.extractors.config import TranslateSettings, ExtractorConfig, NerConfig, resolve_paths
from ladygraph.extractors.llm_okf import ContextPick
from ladygraph.llm.base import LlmError
from ladygraph.llm.fake import FakeLlmClient
from ladygraph.llm.translate import Glossary, Term
from ladygraph.ner import FakeSpanTagger
from ladygraph.translation import AlignedConfig, term_hint
from datetime import datetime
from pathlib import Path

NOW = datetime(2026, 11, 29, tzinfo=DEFAULT_TZ)
ONTOLOGY = Ontology.from_yaml("types:\n  rule: {description: A limit}\n  unit: {description: A unit}\nrelations: {}\n")
SOURCE = "Gioi han la 5 moi nguoi.\nPhong A duyet."                       # the original language (made up)
CFG = NerConfig(labels={"org": "unit", "lim": "rule"}, window_words=8, overlap_words=2)
RULES = {"org": ["Office A"], "lim": ["limit"]}
GOOD = "[1] The limit is 5 per person.\n[2] Office A approves."


def doc(text=SOURCE):
    p = Passage(address="pg://t/D1#0", text=text, fingerprint=passage_fingerprint(text), section="S")
    return Document(address="pgdoc://t/D1", scope="t", unit="D1", shape="map", title="t", passages=[p], metadata={}, access_labels=["internal"],
                    version=DocVersion(file="1|a", metadata="m", passages=DocVersion.of_passages([p.fingerprint])))


def quote_reply(quote):
    return quote                                                  # the back-quote is a plain-text request


def pick(label):
    return ContextPick(choice=None, new_label=label, new_description=f"{label} topics")


def build(translate=GOOD, quotes=("Gioi han", "Phong A"), settings=None, document=None, more_translations=(), **kw):
    t = FakeLlmClient([translate, *more_translations])
    q = FakeLlmClient([quote_reply(x) for x in quotes])
    llm = FakeLlmClient([pick("A"), pick("B")])
    ex = TranslateNerExtractor(llm, FakeSpanTagger(RULES), CFG, settings, translate_llm=t, backquote_llm=q, clock=lambda: NOW, **kw)
    document = document or doc()
    out = ex.extract(document, {p.fingerprint for p in document.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)
    return ex, out, (t, q, llm)


def evidence_text(concept, document=None):
    passage = faithful((document or doc()).passages[0].text)
    e = concept.evidence[0]
    return passage[e.start:e.start + e.length]


def test_concepts_are_in_the_tagged_language_and_evidence_is_a_verbatim_span_of_the_original():
    ex, out, (t, q, llm) = build()
    by = {c.title: c for c in out.concepts}
    assert set(by) == {"Office A", "limit"} and by["Office A"].type == "unit" and by["limit"].type == "rule"
    assert evidence_text(by["Office A"]) == "Phong A" and evidence_text(by["limit"]) == "Gioi han"          # the original's words, not the English ones
    assert t.usage.calls == 1 and q.usage.calls == 2 and llm.usage.calls == 2                                 # one numbered translation, two back-quotes, two placements
    assert ex.stats["exact"] == 2 and ex.stats["segments"] == 2 and ex.stats["numbering_valid_first_try"] == 1
    _, report = validate_contribution(out, ONTOLOGY, {})
    assert report.ok, report.errors


def test_a_quote_that_is_not_in_the_segment_falls_back_to_the_whole_segment():
    ex, out, _ = build(quotes=("Gioi han", "not there at all"))
    office = next(c for c in out.concepts if c.title == "Office A")
    assert evidence_text(office) == "Phong A duyet." and ex.stats["segment_level"] == 1 and ex.stats["exact"] == 1


def test_a_quote_that_occurs_twice_in_the_passage_is_refused_for_the_whole_segment():
    text = "Gioi han la 5 moi nguoi.\nPhong A duyet. Phong A cho."
    ex, out, _ = build(document=doc(text), quotes=("Gioi han", "Phong A"))
    office = next(c for c in out.concepts if c.title == "Office A")
    assert ex.stats["ambiguous_exact_refused"] == 1 and evidence_text(office, doc(text)) == "Phong A duyet. Phong A cho."


def test_a_failed_back_quote_call_gives_segment_level_evidence_not_an_error():
    def boom(system, prompt, schema):
        raise LlmError("endpoint down")
    t, llm = FakeLlmClient([GOOD]), FakeLlmClient([pick("A"), pick("B")])
    ex = TranslateNerExtractor(llm, FakeSpanTagger(RULES), CFG, translate_llm=t, backquote_llm=FakeLlmClient([boom, boom]), clock=lambda: NOW)
    d = doc()
    out = ex.extract(d, {p.fingerprint for p in d.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)
    assert len(out.concepts) == 2 and ex.stats["segment_level"] == 2


def test_a_translation_that_fails_the_check_is_retried_with_the_stronger_model_only_for_that_line():
    bad = "[1] The limit is 6 per person.\n[2] Office A approves."                      # the number changed
    escalate_llm = FakeLlmClient(["The limit is 5 per person."])
    ex, out, (t, q, llm) = build(translate=bad, escalate_llm=escalate_llm)
    assert escalate_llm.usage.calls == 1 and ex.stats["escalated"] == 1 and ex.stats["still_flagged"] == 0
    assert {c.title for c in out.concepts} == {"Office A", "limit"}


def test_without_an_escalation_model_a_flagged_line_is_counted_not_retried():
    ex, _, (t, *_) = build(translate="[1] The limit is 6 per person.\n[2] Office A approves.")
    assert ex.stats["still_flagged"] == 1 and ex.stats["escalated"] == 0


def test_missing_numbered_lines_are_translated_one_by_one():
    ex, out, (t, *_) = build(translate="[1] The limit is 5 per person.", more_translations=("Office A approves.",))
    assert t.usage.calls == 2 and ex.stats["refilled"] == 1


def test_spans_that_are_bare_numbers_or_too_short_or_ignored_are_dropped():
    rules = {"org": ["Office A", "Q1", "5"], "lim": ["limit"]}
    t = FakeLlmClient([GOOD])
    ex = TranslateNerExtractor(FakeLlmClient([pick("A"), pick("B")]), FakeSpanTagger(rules), CFG, TranslateSettings(ignore=[r"^Office"]),
                             translate_llm=t, backquote_llm=FakeLlmClient([quote_reply("Gioi han")]), clock=lambda: NOW)
    d = doc()
    out = ex.extract(d, {p.fingerprint for p in d.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)
    assert {c.title for c in out.concepts} == {"limit"} and ex.stats["junk"] >= 2


def test_term_hints_and_the_settings_reach_the_prompts():
    seen = []
    t = FakeLlmClient([lambda system, prompt, schema: seen.append(prompt) or GOOD])
    s = TranslateSettings(translation=AlignedConfig(source_language="Xish", domain="rules"))
    ex = TranslateNerExtractor(FakeLlmClient([pick("A"), pick("B")]), FakeSpanTagger(RULES), CFG, s, translate_llm=t,
                             backquote_llm=FakeLlmClient([quote_reply("Gioi han"), quote_reply("Phong A")]), hints=lambda text: "\n\nHINT", clock=lambda: NOW)
    d = doc()
    ex.extract(d, {p.fingerprint for p in d.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)
    assert "Xish" in seen[0] and "rules" in seen[0] and seen[0].endswith("HINT")


def test_term_hint_lists_the_terms_found_longest_first_and_drops_one_inside_a_longer_term():
    g = Glossary(terms=(Term(vi=("ngan hang quoc dan", "nh"), en="National Bank", expect=("bank",), ok_if=()),
                        Term(vi=("quoc dan",), en="Citizen", expect=("citizen",), ok_if=()),
                        Term(vi=("zzz",), en="Z", expect=("z",), ok_if=()),
                        Term(vi=("duyet",), en="approve", expect=("approv",), ok_if=(), status="rejected")), examples=())
    assert term_hint("Ngan hang Quoc dan duyet", g) == "\n\nGlossary (use these renderings): ngan hang quoc dan = National Bank"
    assert term_hint("nothing here", g) == ""


# ---------- the flag ----------

def test_the_factory_builds_the_translate_kind_and_the_flag_selects_it():
    cfg = ExtractorConfig.model_validate({"kind": "llm_okf", "ner": {"labels": {"org": "unit"}}, "translate": {"translation": {"source_language": "Xish"}}})
    ex = build_extractor(cfg, llm=FakeLlmClient([]), tagger=FakeSpanTagger({}), env={ENV_FLAG: "translate_ner"})
    assert type(ex) is TranslateNerExtractor and ex.settings.translation.source_language == "Xish" and ex.translate_llm is ex.llm
    with pytest.raises(ValueError, match="ner:"):
        build_extractor(ExtractorConfig(), llm=FakeLlmClient([]), env={ENV_FLAG: "translate_ner"})


def test_each_optional_model_of_the_translate_section_is_built_from_its_own_config_and_the_verifier_joins_the_check(tmp_path, monkeypatch):
    import ladygraph.extractors.build as build_module
    cfg = ExtractorConfig.model_validate({
        "kind": "translate_ner", "ner": {"labels": {"org": "unit"}},
        "translate": {"translate_llm": {"backend": "litert", "model": "models/e2b.litertlm"},
                    "verify_llm": {"backend": "litert", "model": "models/judge.litertlm"}}})
    cfg = resolve_paths(cfg, tmp_path)
    assert cfg.translate.translate_llm.model == str(tmp_path / "models" / "e2b.litertlm")           # paths are taken from the file's folder
    verdict = {"verdicts": [{"source_start": "source text", "verdict": "major", "errors": [{"type": "wrong_term", "source": "a", "correct": "b"}]}]}
    fakes = {"e2b.litertlm": FakeLlmClient([]), "judge.litertlm": FakeLlmClient([lambda s, p, schema: schema.model_validate(verdict)])}
    monkeypatch.setattr(build_module, "build_llm", lambda c: fakes[Path(c.model).name])
    ex = build_extractor(cfg, llm=FakeLlmClient([]), tagger=FakeSpanTagger({}), env={})
    assert ex.translate_llm is fakes["e2b.litertlm"] and ex.backquote_llm is ex.llm and ex.escalate_llm is None
    assert ex.check("source text", "a 6") == ["numbers differ from the source", "wrong_term: 'a' -> 'b'"]      # the basic check and the verifier's verdict
    assert fakes["judge.litertlm"].usage.calls == 1


def test_the_translate_section_is_strict():
    with pytest.raises(ValidationError):
        TranslateSettings(translate_llmm=None)
    with pytest.raises(ValidationError):
        ExtractorConfig.model_validate({"kind": "translate_ner", "translate": {}})              # a tagger section is still required


def test_a_one_word_concept_or_a_bare_figure_is_not_a_contact_detail():
    """Regression: the check once counted words, so every one-word concept and quote ("KPI", "limit", "70%") was dropped."""
    from ladygraph.core.redaction import only_contact_detail as contact
    for kept in ("limit", "KPI", "70%", "two words", "contact the desk at x@y.vn"):
        assert not contact(kept), kept
    for dropped in ("x@y.vn", "[email]", "call [phone]", "tel 0912345678", "0912345678"):
        assert contact(dropped), dropped


def test_a_client_without_plain_text_support_is_asked_through_a_one_field_schema():
    """Remote clients answer in JSON: the numbered lines travel in a `text` field."""
    class StructuredOnly:
        model = "structured-only"
        usage = FakeLlmClient([]).usage
        def complete(self, system, prompt, schema):
            return schema.model_validate({"text": GOOD})
    ex = TranslateNerExtractor(FakeLlmClient([pick("A"), pick("B")]), FakeSpanTagger(RULES), CFG, translate_llm=StructuredOnly(),
                             backquote_llm=FakeLlmClient([quote_reply("Gioi han"), quote_reply("Phong A")]), clock=lambda: NOW)
    d = doc()
    out = ex.extract(d, {p.fingerprint for p in d.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)
    assert {c.title for c in out.concepts} == {"Office A", "limit"}


def test_the_back_quote_may_come_wrapped_in_quotation_marks_and_none_means_no_quote():
    """A small model answers in plain text: `"Phong A"` is accepted, `NONE` is the segment-level fallback. Both were measured on a real model."""
    ex, out, (t, q, llm) = build(quotes=('"Gioi han"', "NONE"))
    by = {c.title: c for c in out.concepts}
    assert evidence_text(by["limit"]) == "Gioi han" and evidence_text(by["Office A"]) == "Phong A duyet."
    assert ex.stats["exact"] == 1 and ex.stats["segment_level"] == 1
    assert "Reply with only those words, or NONE" in q.requests[0]["prompt"] and q.requests[0]["schema"] is None


def test_translate_relations_are_read_from_the_original_text_with_the_found_concepts_listed_and_the_quote_is_in_the_original():
    """The concept words are English; the model reads the original passage, so the relation's quote must be original words, verified in code."""
    onto = Ontology.from_yaml("types:\n  rule: {description: A limit}\n  unit: {description: A unit}\n"
                              "relations:\n  APPROVED_BY: {description: A rule is approved by a unit, from: [rule], to: [unit]}\n")
    rel = FakeLlmClient([lambda system, prompt, schema: schema.model_validate({"candidates": [], "relations": [
        {"source": "limit", "type": "APPROVED_BY", "target": "Office A", "quote": "Phong A duyet"}]})])
    llm = FakeLlmClient([pick("A"), pick("B")])
    ex = TranslateNerExtractor(llm, FakeSpanTagger(RULES), CFG, translate_llm=FakeLlmClient([GOOD]),
                             backquote_llm=FakeLlmClient([quote_reply("Gioi han"), quote_reply("Phong A")]), relations_llm=rel, clock=lambda: NOW)
    d = doc()
    out = ex.extract(d, {p.fingerprint for p in d.passages}, onto, ContextRegistry("t", []), [], False)
    prompt = rel.requests[0]["prompt"]
    assert SOURCE.split("\n")[1] in prompt and "- limit (rule); found at: Gioi han" in prompt and "- Office A (unit); found at: Phong A" in prompt
    limit = next(c for c in out.concepts if c.title == "limit")
    assert [r.type for r in limit.relations] == ["APPROVED_BY"] and ex.stats["relation_calls"] == 1
    assert "Phong A duyet" in {faithful(d.passages[0].text)[e.start:e.start + e.length] for e in limit.evidence}     # evidence for the relation: original words
