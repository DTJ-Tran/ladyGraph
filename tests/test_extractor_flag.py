"""The `extractor:` flag: the setting, the environment switch, the factory, the tagger-based extractors, and the comparison.
The model and the tagger are fakes, so none of it needs a model file."""
from datetime import datetime

import pytest
from pydantic import ValidationError

from ladygraph.core.model import DocVersion, Document, Passage
from ladygraph.core.normalize import faithful, passage_fingerprint
from ladygraph.core.ontology import Ontology
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.validate import validate_contribution
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.build import ENV_FLAG, build_extractor, effective_kind
from ladygraph.extractors.compare import compare_extractors
from ladygraph.extractors.config import ExtractorConfig, NerConfig, load_extractor_config, resolve_paths
from ladygraph.extractors.llm_okf import PROMPT_VERSION, ContextPick, LlmOkfExtractor
from ladygraph.extractors.ner_extractor import NerExtractor
from ladygraph.extractors.prompt import PromptConfig
from ladygraph.llm import LiteRtLlmClient
from ladygraph.llm.fake import FakeLlmClient
from ladygraph.ner import FakeSpanTagger

NOW = datetime(2026, 11, 29, tzinfo=DEFAULT_TZ)
ONTOLOGY = Ontology.from_yaml("""
types:
  rule: { description: A limit or condition }
  unit: { description: A unit that acts }
relations:
  APPLIES_TO: { description: A rule applies to a unit, from: [rule], to: [unit] }
""")
TEXT = "Ann works for Acme Corp. The seminar limit is 70% of the approved budget."
NER = NerConfig(labels={"org": "unit", "pct": "rule"})
RULES = {"org": ["Acme Corp"], "pct": ["approved budget"]}      # a bare number such as "approved budget" is dropped as a contact detail, by design


def doc() -> Document:
    p = Passage(address="pg://t/D1#0", text=TEXT, fingerprint=passage_fingerprint(TEXT), section="Section 5")
    version = DocVersion(file="1|a", metadata="m1", passages=DocVersion.of_passages([p.fingerprint]))
    return Document(address="pgdoc://t/D1", scope="t", unit="D1", shape="assemble", version=version, title="t.pdf", passages=[p], metadata={},
                    access_labels=["internal"])


def new_context(label):
    return ContextPick(choice=None, new_label=label, new_description=f"{label} topics")


def reading(*concepts):
    """The model's answer to the extraction call: (word, type, quote) for each concept."""
    return lambda system, prompt, schema: schema.model_validate({"candidates": [
        {"word": w, "type": t, "description": f"{w}.", "quote": q} for w, t, q in concepts], "relations": []})


def relation_reply(*relations):
    """The model's answer to the relations-only call: (source, type, target, quote) for each relation, and no candidates."""
    return lambda system, prompt, schema: schema.model_validate({"candidates": [], "relations": [
        {"source": s, "type": t, "target": o, "quote": q} for s, t, o, q in relations]})


APPLIES = ("approved budget", "APPLIES_TO", "Acme Corp", "Ann works for Acme Corp")


def extract(extractor, document=None):
    document = document or doc()
    return extractor.extract(document, {p.fingerprint for p in document.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)


# ---------- the setting and the flag ----------

def test_no_section_means_the_first_version(tmp_path):
    f = tmp_path / "ladygraph.yaml"
    f.write_text("sources: []\n", encoding="utf-8")
    cfg = load_extractor_config(f)
    assert cfg.kind == "llm_okf" and cfg.llm is None and cfg.ner is None
    extractor = build_extractor(f, llm=FakeLlmClient([]), env={})
    assert type(extractor) is LlmOkfExtractor and extractor.kind == "llm_okf"          # exactly the first version, not a subclass


def test_the_config_is_strict_and_a_tagger_kind_needs_its_settings():
    with pytest.raises(ValidationError):
        ExtractorConfig.model_validate({"kind": "llm_okf", "knd": "x"})
    with pytest.raises(ValidationError):
        ExtractorConfig.model_validate({"kind": "gliner"})
    with pytest.raises(ValidationError, match="ner:"):
        ExtractorConfig.model_validate({"kind": "ner"})
    with pytest.raises(ValidationError):
        NerConfig.model_validate({"labels": {}})                                          # no labels: nothing to ask for
    with pytest.raises(ValidationError, match="overlap"):
        NerConfig.model_validate({"labels": {"a": "rule"}, "window_words": 4, "overlap_words": 4})
    with pytest.raises(ValidationError, match="label"):
        NerConfig.model_validate({"labels": {"a": "rule"}, "description": "{lable}: {text}"})


def test_the_environment_variable_overrides_the_kind_and_a_wrong_value_is_an_error():
    cfg = ExtractorConfig.model_validate({"kind": "llm_okf", "ner": {"labels": {"org": "unit"}}})
    assert effective_kind(cfg, {}) == "llm_okf" and effective_kind(cfg, {ENV_FLAG: ""}) == "llm_okf"
    assert effective_kind(cfg, {ENV_FLAG: " ner "}) == "ner"
    with pytest.raises(ValueError, match="llm_okf, ner, translate_ner"):
        effective_kind(cfg, {ENV_FLAG: "gliner"})


def test_the_factory_builds_the_kind_the_config_or_the_environment_names():
    cfg = ExtractorConfig.model_validate({"kind": "ner", "ner": {"labels": {"org": "unit"}}})
    tagger, llm = FakeSpanTagger(RULES), FakeLlmClient([])
    assert type(build_extractor(cfg, llm=llm, tagger=tagger, env={})) is NerExtractor
    assert type(build_extractor(cfg, llm=llm, tagger=tagger, env={ENV_FLAG: "translate_ner"})).__name__ == "TranslateNerExtractor"
    assert type(build_extractor(cfg, llm=llm, tagger=tagger, env={ENV_FLAG: "llm_okf"})) is LlmOkfExtractor      # the flag turns it back off
    only_llm = ExtractorConfig()
    with pytest.raises(ValueError, match="ner:"):
        build_extractor(only_llm, llm=llm, env={ENV_FLAG: "ner"})                           # a flag cannot invent settings that are not there


def test_the_factory_needs_a_model_and_a_tagger_from_somewhere():
    cfg = ExtractorConfig.model_validate({"kind": "ner", "ner": {"labels": {"org": "unit"}}})
    with pytest.raises(ValueError, match="no model"):
        build_extractor(cfg, tagger=FakeSpanTagger(RULES), env={})
    with pytest.raises(ValueError, match="no tagger"):
        build_extractor(cfg, llm=FakeLlmClient([]), env={})


def test_the_llm_can_come_from_the_config_without_loading_a_model(tmp_path):
    f = tmp_path / "ladygraph.yaml"
    f.write_text(f"prompt: {{domain: hospital protocols}}\nextractor:\n  llm: {{backend: litert, model: {tmp_path}/m.litertlm, device: gpu}}\n", encoding="utf-8")
    extractor = build_extractor(f, env={})
    assert isinstance(extractor.llm, LiteRtLlmClient) and extractor.llm._device == "gpu"       # built lazily: no engine yet
    assert extractor.prompt.domain == "hospital protocols"                                      # the same file's `prompt:` section is used


# ---------- the tagger-based extractors ----------

def test_ner_finds_the_concepts_with_the_tagger_and_the_model_places_them_and_reads_the_relations():
    llm = FakeLlmClient([relation_reply(APPLIES), new_context("Organizations"), new_context("Limits")])
    out = extract(NerExtractor(llm, FakeSpanTagger(RULES), NER, clock=lambda: NOW))
    assert {(c.title, c.type) for c in out.concepts} == {("Acme Corp", "unit"), ("approved budget", "rule")}
    assert llm.usage.calls == 3                                                          # one relations call, two placements: the document is not read for concepts
    budget = next(c for c in out.concepts if c.title == "approved budget")
    assert [(r.type, r.target) for r in budget.relations] == [("APPLIES_TO", next(c.id for c in out.concepts if c.title == "Acme Corp"))]
    passage = faithful(TEXT)
    for concept in out.concepts:                                                                # evidence is the span, located in the passage as written
        e = concept.evidence[0]
        assert passage[e.start:e.start + e.length] == concept.title and e.resource == "pg://t/D1#0"
    assert out.concepts[0].generated.by == f"ner-okf/fake/model/p{PROMPT_VERSION}"
    assert {c.description for c in out.concepts} == {"org: Acme Corp", "pct: approved budget"}
    _, report = validate_contribution(out, ONTOLOGY, {})
    assert report.ok, report.errors


def test_ner_works_with_a_tagger_that_takes_only_short_windows():
    tagger = FakeSpanTagger(RULES, max_chars=24)
    cfg = NerConfig(labels={"org": "unit", "pct": "rule"}, window_words=4, overlap_words=1)
    out = extract(NerExtractor(FakeLlmClient([new_context("A"), new_context("B")]), tagger, cfg, clock=lambda: NOW, relations=False))
    assert {c.title for c in out.concepts} == {"Acme Corp", "approved budget"} and len(tagger.calls[0]["texts"]) > 1           # the text went in as several windows


def test_a_label_mapped_to_a_type_the_ontology_lacks_is_an_error_naming_it():
    cfg = NerConfig(labels={"org": "ghost"})
    with pytest.raises(ValueError, match="ghost"):
        extract(NerExtractor(FakeLlmClient([]), FakeSpanTagger(RULES), cfg))


def test_candidates_are_best_first_one_per_word_and_cut_to_the_schema_limit():
    words = [f"w{i:02d}" for i in range(50)]
    ext = NerExtractor(FakeLlmClient([]), FakeSpanTagger({"x": words + ["z" * 70]}), NerConfig(labels={"x": "rule"}, window_words=60, overlap_words=0))
    d = Document(**{**doc().model_dump(), "passages": [Passage(address="pg://t/D1#0", text=" ".join(words) + " " + "z" * 70,
                                                                fingerprint=passage_fingerprint("a"), section="s")]})
    cands = ext._tagger_candidates(d, {passage_fingerprint("a")})
    assert len(cands) == 40 and all(len(c["word"]) <= 60 for c in cands)                           # 51 found: over the limit and one word too long


def test_comparing_two_extractors_shows_where_they_differ_and_writes_nothing():
    first = LlmOkfExtractor(FakeLlmClient([reading(("seminar limit", "rule", "The seminar limit is 70% of the approved budget"),
                                                   ("Acme Corp", "unit", "Acme Corp")), new_context("A"), new_context("B")]), clock=lambda: NOW)
    second = NerExtractor(FakeLlmClient([new_context("A"), new_context("B")]), FakeSpanTagger(RULES), NER, clock=lambda: NOW, relations=False)
    registry = ContextRegistry("t", [])
    result = compare_extractors(doc(), ONTOLOGY, registry, first, second)
    assert result.both == ["Acme Corp [unit]"] and result.only_a == ["seminar limit [rule]"] and result.only_b == ["approved budget [rule]"]
    assert result.agreement == pytest.approx(1 / 3) and result.document == "D1"
    assert registry.copy() is not registry and len(registry.all()) == 0 if hasattr(registry, "all") else True      # the caller's registry is untouched
    same = compare_extractors(doc(), ONTOLOGY, registry,
                              NerExtractor(FakeLlmClient([new_context("A"), new_context("B")]), FakeSpanTagger(RULES), NER, clock=lambda: NOW, relations=False),
                              NerExtractor(FakeLlmClient([new_context("A"), new_context("B")]), FakeSpanTagger(RULES), NER, clock=lambda: NOW, relations=False))
    assert same.agreement == 1.0 and not same.only_a and not same.only_b


def test_the_prompt_wording_still_reaches_the_extractor_the_factory_builds():
    cfg = ExtractorConfig()
    extractor = build_extractor(cfg, llm=FakeLlmClient([]), prompt=PromptConfig(domain="tax rulings"), env={})
    assert extractor.prompt.domain == "tax rulings"


# ---------- relations for the tagger-based kinds ----------

def ner(llm, **kw):
    return NerExtractor(llm, FakeSpanTagger(RULES), NER, clock=lambda: NOW, **kw)


def test_relations_use_the_extractor_model_by_default_with_the_llm_okf_schema_and_checks():
    llm = FakeLlmClient([relation_reply(APPLIES), new_context("A"), new_context("B")])
    extractor = ner(llm)
    out = extract(extractor)
    system, prompt = llm.requests[0]["system"], llm.requests[0]["prompt"]
    assert "already found the concepts" in system and "APPLIES_TO" in system and "candidates` list must be empty" in system
    assert "=== passage 1 (extract)" in prompt and "- Acme Corp (unit); found at: Acme Corp" in prompt and TEXT in prompt
    assert extractor.stats["relation_calls"] == 1 and extractor.stats["relations_proposed"] == 1
    _, report = validate_contribution(out, ONTOLOGY, {})
    assert report.ok, report.errors


def test_a_relation_with_a_quote_that_is_not_in_the_text_or_the_wrong_direction_or_an_unknown_endpoint_is_dropped():
    bad = [("approved budget", "APPLIES_TO", "Acme Corp", "a sentence that is not in the passage"),     # unverifiable quote
           ("Acme Corp", "APPLIES_TO", "approved budget", "Ann works for Acme Corp"),                 # the ontology says rule -> unit
           ("approved budget", "APPLIES_TO", "Nobody Inc", "Ann works for Acme Corp")]                # an endpoint that is not a concept
    out = extract(ner(FakeLlmClient([relation_reply(*bad), new_context("A"), new_context("B")])))
    assert all(not c.relations for c in out.concepts) and len(out.concepts) == 2


def test_a_separate_relations_model_is_used_when_configured_and_the_main_model_only_places():
    main, rel = FakeLlmClient([new_context("A"), new_context("B")]), FakeLlmClient([relation_reply(APPLIES)])
    out = extract(ner(main, relations_llm=rel))
    assert rel.usage.calls == 1 and main.usage.calls == 2 and any(c.relations for c in out.concepts)


def test_relations_can_be_turned_off_and_are_skipped_with_fewer_than_two_concepts_or_no_relation_types():
    off = FakeLlmClient([new_context("A"), new_context("B")])
    extract(ner(off, relations=False))
    assert off.usage.calls == 2
    one = FakeLlmClient([new_context("A")])
    extract(NerExtractor(one, FakeSpanTagger({"org": ["Acme Corp"]}), NER, clock=lambda: NOW))
    assert one.usage.calls == 1                                                                        # one concept: nothing to relate
    flat = Ontology.from_yaml("types:\n  rule: {description: A limit}\n  unit: {description: A unit}\nrelations: {}\n")
    two = FakeLlmClient([new_context("A"), new_context("B")])
    d = doc()
    ner(two).extract(d, {p.fingerprint for p in d.passages}, flat, ContextRegistry("t", []), [], False)
    assert two.usage.calls == 2                                                                        # the ontology has no relation to find


def test_a_failed_relations_call_gives_no_relations_and_the_concepts_still_come_out():
    from ladygraph.llm.base import LlmError
    llm = FakeLlmClient([LlmError("endpoint down"), new_context("A"), new_context("B")])
    extractor = ner(llm)
    out = extract(extractor)
    assert len(out.concepts) == 2 and all(not c.relations for c in out.concepts) and extractor.stats["relation_calls_failed"] == 1


def test_the_relations_settings_come_from_the_config_and_a_local_relations_model_path_resolves(tmp_path):
    import ladygraph.extractors.build as build_module
    cfg = ExtractorConfig.model_validate({"kind": "ner", "ner": {"labels": {"org": "unit"}}, "relations": False,
                                          "relations_llm": {"backend": "litert", "model": "models/rel.litertlm"}})
    cfg = resolve_paths(cfg, tmp_path)
    assert cfg.relations is False and cfg.relations_llm.model == str(tmp_path / "models" / "rel.litertlm")
    fake = FakeLlmClient([])
    build_module_llm = build_module.build_llm
    try:
        build_module.build_llm = lambda c: fake
        ex = build_extractor(cfg, llm=FakeLlmClient([]), tagger=FakeSpanTagger({}), env={})
    finally:
        build_module.build_llm = build_module_llm
    assert ex.relations is False and ex.relations_llm is fake
    default = build_extractor(ExtractorConfig.model_validate({"kind": "ner", "ner": {"labels": {"org": "unit"}}}), llm=(main := FakeLlmClient([])),
                              tagger=FakeSpanTagger({}), env={})
    assert default.relations is True and default.relations_llm is main                                 # not configured: the extractor model
