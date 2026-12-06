"""Hello world: the same document through each way of extracting concepts, and what each one asks the model to do.

    PYTHONPATH=. python tutorial/09_extractor_modes/hello_modes.py

The mode is one setting, `extractor.kind` in the config file (or LADYGRAPH_EXTRACTOR=ner for one run). Each mode has its own file here,
so you can see what it needs: open llm_okf.yaml, ner.yaml and translate_ner.yaml next to this script. A real deployment keeps one
ladygraph.yaml and changes `kind`.
The document is Spanish. The tagger only knows English words, like a GLiNER model that was not trained on Spanish.
"""
import yaml
from _demo import HERE, MODES, ScriptedModel, build, evidence_text, extract

WHAT = {"llm_okf": "a model reads the document and lists the concepts (the default)",
        "ner": "a tagger finds the concepts in the ORIGINAL text; a model places them and finds relations",
        "translate_ner": "the text is translated, the tagger finds concepts in the translation, quotes map back to the original"}

for kind in MODES:
    model = ScriptedModel()
    out = extract(build(kind, model))
    sections = list(yaml.safe_load((HERE / f"{kind}.yaml").read_text(encoding="utf-8"))["extractor"])
    print(f"== kind: {kind}\n   {WHAT[kind]}\n   config {kind}.yaml has these extractor sections: {sections}")
    for c in out.concepts:
        print(f"   concept {c.title!r:24} [{c.type}]  evidence in the original: {evidence_text(c)!r}")
    if not out.concepts:
        print("   no concepts: the tagger found no English words in a Spanish text")
    relations = [(c.title, r.type) for c in out.concepts for r in c.relations]
    print("   relations:", relations or "none")
    print("   the model was asked to:" + ("" if model.asked else " nothing (no concepts, so nothing to place)"))
    for task, n in model.asked.items():
        print(f"      {n} x {task}")
    print()
