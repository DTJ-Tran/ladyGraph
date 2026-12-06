"""Hello world: run two modes on one document and see where they differ, without writing anything to an index.

    PYTHONPATH=. python tutorial/09_extractor_modes/hello_compare.py

Use this before switching a deployment from one mode to another: it shows what you would gain or lose on your own documents.
"""
from _demo import ONTOLOGY, ScriptedModel, TEXT, build, document
from ladygraph.core.normalize import faithful
from ladygraph.core.registry import ContextRegistry
from ladygraph.extractors.compare import compare_extractors

result = compare_extractors(document(), ONTOLOGY, ContextRegistry("demo", []),
                            build("llm_okf", ScriptedModel()), build("translate_ner", ScriptedModel()))

print("Compared by concept word:")
print("   only llm_okf      :", result.only_a)
print("   only translate_ner:", result.only_b)
print("   both              :", result.both, f"| agreement {result.agreement:.0%}")
print("   The words differ because they are in different languages (Spanish from the reading, English from the translation).")

passage = faithful(TEXT)
second_line = passage.index("La Oficina")


def lines_pointed_at(contribution):
    return sorted({1 if e.start < second_line else 2 for c in contribution.concepts for e in c.evidence})


print("\nCompared by evidence: which lines of the ORIGINAL does each mode point at?")
print("   llm_okf       :", lines_pointed_at(result.a))
print("   translate_ner :", lines_pointed_at(result.b))
print("   The modes agree on WHERE the knowledge is, even when they name it differently.")
