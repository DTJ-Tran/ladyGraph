"""The `prompt:` config: a domain-agnostic default, wording injected from ladygraph.yaml, a typo is an error, the stamp says which wording."""
import json
import logging
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from ladygraph.core.model import DocVersion, Document, Passage
from ladygraph.core.normalize import passage_fingerprint
from ladygraph.core.ontology import Ontology
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.llm_okf import PROMPT_VERSION, ContextPick, LlmOkfExtractor
from ladygraph.extractors.prompt import PromptConfig, load_prompt
from ladygraph.llm.fake import FakeLlmClient

NOW = datetime(2026, 11, 29, tzinfo=DEFAULT_TZ)
TYPES, RELATIONS = ["rule", "unit"], ["APPLIES_TO"]
FINANCE = Path(__file__).parent.parent / "docs" / "prompt.example.yaml"
ONTOLOGY = Ontology.from_yaml("""
types:
  rule: { description: A limit or condition }
  unit: { description: A unit that acts }
relations:
  APPLIES_TO: { description: A rule applies to a unit, from: [rule], to: [unit] }
""")


def system(cfg: PromptConfig, types=TYPES, relations=RELATIONS) -> str:
    return cfg.render_system(brief="BRIEF-OF-THE-ONTOLOGY", types=types, relations=relations)


def test_the_default_prompt_names_no_domain_and_no_language():
    text = system(PromptConfig())
    for word in ("Vietnamese", "bank", "Điều", "diacritics in Vietnamese"):
        assert word not in text
    assert text.startswith("You index documents.") and "BRIEF-OF-THE-ONTOLOGY" in text
    assert "Relations: add one only when the text states it" in text


def test_configured_wording_replaces_the_defaults():
    cfg = PromptConfig(domain="hospital protocols", concept_hint="a dose, a step or a role", word_language="English",
                       description_language="Vietnamese", skip=["page numbers"], extra="Prefer drug names.")
    text = system(cfg)
    assert "You index hospital protocols." in text and "A concept is a dose, a step or a role." in text
    assert "in English." in text and "written in Vietnamese" in text and "- Skip page numbers." in text
    assert text.index("Prefer drug names.") < text.index("Example")


def test_braces_in_the_wording_do_not_break_the_prompt():
    assert "{not a slot}" in system(PromptConfig(domain="{not a slot} notes", extra="Use {braces} freely."))


def test_the_example_resolves_first_and_last_to_the_ontology_types_and_is_valid_json():
    answer = system(PromptConfig()).split("Answer: ")[1]
    data = json.loads(answer)
    assert [c["type"] for c in data["candidates"]] == ["rule", "unit"] and data["relations"] == []
    assert json.loads(system(PromptConfig(), relations=[]).split("Answer: ")[1])["candidates"]          # no relations key when none offered


def test_an_example_naming_a_type_the_ontology_lacks_is_left_out_with_a_warning(caplog):
    cfg = PromptConfig.model_validate({"example": {"passage": "p", "candidates": [
        {"word": "w", "type": "ghost", "description": "d", "quote": "p"}]}})
    with caplog.at_level(logging.WARNING, logger="ladygraph.prompt"):
        assert "Example" not in system(cfg)
    assert "ghost" in caplog.text
    assert "Example" not in system(PromptConfig(example=None))


def test_a_typo_in_a_key_is_an_error():
    with pytest.raises(ValidationError):
        PromptConfig.model_validate({"domian": "x"})
    with pytest.raises(ValidationError):
        PromptConfig.model_validate({"pick": {"lable_language": "x"}})


def test_load_prompt_reads_the_prompt_section_and_defaults_without_one(tmp_path):
    (tmp_path / "none.yaml").write_text("sources: []\n", encoding="utf-8")
    (tmp_path / "some.yaml").write_text("sources: []\nprompt:\n  domain: tax rulings\n", encoding="utf-8")
    assert load_prompt(tmp_path / "none.yaml") == PromptConfig()
    assert load_prompt(tmp_path / "some.yaml").domain == "tax rulings"


def test_the_finance_example_reproduces_the_earlier_wording():
    cfg = load_prompt(FINANCE)
    text = system(cfg)
    for expected in ("You index Vietnamese bank policy text.", "in Vietnamese with diacritics", 'Skip article numbers ("Điều 5")',
                     "Passage: Điều 9. Mức chi hội thảo", '"type": "rule"', '"type": "unit"', "Phòng Hành chính"):
        assert expected in text
    pick = cfg.render_pick_system()
    assert "topic tree for Vietnamese bank policies" in pick and 'for example "Chi phí tiếp khách"' in pick
    assert "short noun phrase in Vietnamese" in pick


def test_the_pick_prompt_follows_the_domain_unless_it_has_its_own():
    assert "topic tree for hospital protocols" in PromptConfig(domain="hospital protocols").render_pick_system()
    assert "topic tree for wards" in PromptConfig(domain="hospital protocols", pick={"domain": "wards"}).render_pick_system()
    assert "for example" not in PromptConfig().render_pick_system()


def test_the_stamp_suffix_is_empty_for_the_default_and_follows_the_wording():
    assert PromptConfig().stamp_suffix() == ""
    a, b = PromptConfig(domain="x"), PromptConfig(domain="y")
    assert a.stamp_suffix() == PromptConfig(domain="x").stamp_suffix() != b.stamp_suffix()
    assert len(a.stamp_suffix()) == 9 and a.stamp_suffix().startswith("-")


def _doc() -> Document:
    text = "Section 5. The seminar limit is 70% of the approved budget."
    p = Passage(address="pg://t/D1#0", text=text, fingerprint=passage_fingerprint(text), section="Section 5")
    version = DocVersion(file="1|a", metadata="m1", passages=DocVersion.of_passages([p.fingerprint]))
    return Document(address="pgdoc://t/D1", scope="t", unit="D1", shape="assemble", version=version, title="t.pdf",
                    passages=[p], metadata={}, access_labels=["internal"])


def _run(prompt):
    doc = _doc()
    found = lambda s, p, schema: schema.model_validate({"candidates": [
        {"word": "seminar limit", "type": "rule", "description": "d", "quote": "The seminar limit is 70% of the approved budget"}], "relations": []})
    fake = FakeLlmClient([found, ContextPick(choice=None, new_label="Budgets", new_description="Budget limits")])
    ext = LlmOkfExtractor(fake, clock=lambda: NOW, prompt=prompt)
    out = ext.extract(doc, {p.fingerprint for p in doc.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)
    return out, fake


def test_the_extractor_sends_the_configured_prompts_and_stamps_its_concepts():
    cfg = PromptConfig(domain="hospital protocols", pick={"label_language": "French"})
    out, fake = _run(cfg)
    assert "You index hospital protocols." in fake.requests[0]["system"]
    assert "short noun phrase in French" in fake.requests[1]["system"]
    assert out.concepts and out.concepts[0].generated.by == f"llm-okf/fake/model/p{PROMPT_VERSION}{cfg.stamp_suffix()}"
    assert cfg.stamp_suffix() != ""


def test_without_a_prompt_argument_the_default_wording_and_the_plain_stamp_are_used():
    out, fake = _run(None)
    assert "You index documents." in fake.requests[0]["system"]
    assert out.concepts[0].generated.by == f"llm-okf/fake/model/p{PROMPT_VERSION}"


def _contact_doc() -> Document:
    text = "Section 5. The seminar limit is 70% of the approved budget. For questions write to the Finance Office at finance@example.com."
    p = Passage(address="pg://t/D2#0", text=text, fingerprint=passage_fingerprint(text), section="Section 5")
    version = DocVersion(file="1|a", metadata="m1", passages=DocVersion.of_passages([p.fingerprint]))
    return Document(address="pgdoc://t/D2", scope="t", unit="D2", shape="assemble", version=version, title="t.pdf",
                    passages=[p], metadata={}, access_labels=["internal"])


def _run_contact(prompt):
    doc = _contact_doc()
    found = lambda s, p, schema: schema.model_validate({"candidates": [
        {"word": "seminar limit", "type": "rule", "description": "The seminar limit.", "quote": "The seminar limit is 70% of the approved budget"}], "relations": []})
    fake = FakeLlmClient([found, ContextPick(choice=None, new_label="Budgets", new_description="Budget limits")])
    ext = LlmOkfExtractor(fake, clock=lambda: NOW, prompt=prompt)
    return ext.extract(doc, {p.fingerprint for p in doc.passages}, ONTOLOGY, ContextRegistry("t", []), [], False)


def test_a_contact_sentence_becomes_evidence_and_the_configured_note_is_added_to_the_description():
    note = "Also says who to contact."
    out = _run_contact(PromptConfig(contact_note=note))
    concept = out.concepts[0]
    assert concept.description.endswith(note) and len(concept.evidence) == 2          # the quote and the contact sentence
    assert "finance@example.com" not in concept.description                            # the index points; it never copies


def test_the_default_contact_note_is_used_when_none_is_configured():
    out = _run_contact(None)
    assert out.concepts[0].description.endswith(PromptConfig().contact_note)
