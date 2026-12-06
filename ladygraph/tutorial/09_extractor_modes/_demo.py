"""Shared setup for the extractor-modes lessons: a small Spanish document, an ontology, a scripted model and an ENGLISH tagger.

Nothing here needs a real model. `ScriptedModel` answers by what each request asks for and counts the requests, so a lesson can print
what each mode asked the model to do. To use real models, pass a real `LlmClient` and tagger to `build_extractor` instead.
"""
import re
from collections import Counter
from pathlib import Path

from ladygraph.core.model import DocVersion, Document, Passage
from ladygraph.core.normalize import faithful, passage_fingerprint
from ladygraph.core.ontology import Ontology
from ladygraph.core.registry import ContextRegistry
from ladygraph.extractors.build import build_extractor
from ladygraph.llm.base import LlmUsage
from ladygraph.ner import FakeSpanTagger

TEXT = "El límite por seminario es 2 millones por persona.\nLa Oficina A aprueba los gastos."
ENGLISH = "[1] The limit per seminar is 2 million per person.\n[2] Office A approves the expenses."
APPROVES = "La Oficina A aprueba los gastos"
ONTOLOGY = Ontology.from_yaml("types:\n  rule: {description: A limit}\n  unit: {description: A unit that acts}\n"
                              "relations:\n  APPROVED_BY: {description: A rule is approved by a unit, from: [rule], to: [unit]}\n")
TAGGER = FakeSpanTagger({"rule": ["limit per seminar"], "unit": ["Office A"]})            # knows English words only
HERE = Path(__file__).parent
MODES = ["llm_okf", "ner", "translate_ner"]                      # one config file per mode: <mode>.yaml in this folder


class ScriptedModel:
    model = "scripted-model"

    def __init__(self):
        self.asked, self.usage = Counter(), LlmUsage()

    def complete(self, system, prompt, schema):
        self.usage.calls += 1
        if schema.__name__ == "ContextPick":
            self.asked["place a concept in the topic tree"] += 1
            return schema(choice=None, new_label="Spending rules", new_description="Limits and who approves them")
        if "already found the concepts" in system:                      # a relations-only request: the concepts are listed in the prompt
            self.asked["find relations between the found concepts"] += 1
            found = dict((kind, word) for word, kind in re.findall(r"^- (.+?) \((\w+)\)", prompt, re.M))
            rel = [{"source": found["rule"], "type": "APPROVED_BY", "target": found["unit"], "quote": APPROVES}] if len(found) == 2 else []
            return schema.model_validate({"candidates": [], "relations": rel})
        self.asked["read the document and list concepts and relations"] += 1
        return schema.model_validate({"candidates": [
            {"word": "límite por seminario", "type": "rule", "description": "Maximum spend per seminar.", "quote": "El límite por seminario es 2 millones por persona"},
            {"word": "Oficina A", "type": "unit", "description": "The office that approves.", "quote": APPROVES}],
            "relations": [{"source": "límite por seminario", "type": "APPROVED_BY", "target": "Oficina A", "quote": APPROVES}]})

    def complete_text(self, system, prompt):
        self.usage.calls += 1
        if "Translate each numbered line" in prompt:
            self.asked["translate the passage into English"] += 1
            return ENGLISH
        self.asked["find the original words behind a concept"] += 1
        return {"limit per seminar": "límite por seminario", "Office A": "Oficina A"}.get(re.search(r"translation: (.+?) \(", prompt).group(1), "NONE")


def build(kind: str, model: ScriptedModel):
    """The extractor for one mode, built from its YAML file exactly as a deployment would. The `llm=` and `tagger=` we pass win over
    the models named in the file, so the lesson runs with stand-ins. env={} ignores LADYGRAPH_EXTRACTOR."""
    return build_extractor(HERE / f"{kind}.yaml", llm=model, tagger=TAGGER, env={})


def document() -> Document:
    p = Passage(address="doc://demo/rules#p1", text=TEXT, fingerprint=passage_fingerprint(TEXT), section="Rules")
    return Document(address="docs://demo/rules", scope="demo", unit="rules", shape="map", title="Spending rules", passages=[p], metadata={},
                    version=DocVersion(file="1", metadata="m", passages=DocVersion.of_passages([p.fingerprint])))


def extract(extractor):
    doc = document()
    return extractor.extract(doc, {p.fingerprint for p in doc.passages}, ONTOLOGY, ContextRegistry("demo", []), [], False)


def evidence_text(concept) -> str:
    e = concept.evidence[0]
    return faithful(TEXT)[e.start:e.start + e.length]
