"""The EXB test ontology loads, and every relation points at a declared type."""
from pathlib import Path

from core.ontology import Ontology

PATH = Path(__file__).parent.parent / "ladygraph" / "tutorial" / "08_extractors" / "ontology.yaml"


def test_every_relation_uses_declared_types():
    ontology = Ontology.load(PATH)
    declared = set(ontology.types)
    for name, spec in ontology.relations.items():
        assert set(spec.from_) <= declared and set(spec.to) <= declared, name


def test_prompt_example_types_and_the_human_only_relation():
    ontology = Ontology.load(PATH)
    types = list(ontology.types)
    assert types[0] == "limit" and types[-1] == "body"          # the extractor's prompt example uses these two
    assert "AMENDS" not in ontology.extractor_brief()           # human-only: never offered to the LLM
    assert ontology.relations["AMENDS"].requires_actor == "human"
