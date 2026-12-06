# Lesson 9: extractor modes, side by side

**What it is for:** there is more than one way to turn a Document into concepts, and the choice is one setting, `extractor.kind` (or `LADYGRAPH_EXTRACTOR=ner` for one run). This lesson runs one tiny Spanish document through all three, with a scripted model and an English-only tagger, and prints what each mode asked the model to do.

| kind | who finds the concepts | the model is asked to |
|---|---|---|
| `llm_okf` (default) | a model reads the document | read the document, then place each concept |
| `ner` | a tagger on the ORIGINAL text | place each concept, and find relations |
| `translate_ner` | a tagger on a translation, grounded in the original | translate, find the original words per concept, place each concept, find relations |

**What you learn:** the three configs, the cost of each in model calls, and why a tagger that does not know the document's language (`ner` here) finds nothing while `translate_ner` fixes it. Evidence is the same shape in every mode: a span of the original, found by code.

**Needs:** nothing. Everything is scripted.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_modes.py` | 31 | **start here.** Loads each mode from its YAML file and prints its concepts, the original words each one points at, relations, and the requests it made. |
| `llm_okf.yaml` | 6 | mode 1. Only `kind` and `llm`. |
| `ner.yaml` | 11 | mode 2. Adds an `ner` section: the tagger model, the labels, the threshold. |
| `translate_ner.yaml` | 16 | mode 3. Adds a `translate` section: the languages, and the optional models for translating, quoting, escalating and checking. |
| `hello_compare.py` | 32 | `compare_extractors` on two modes: by concept word (0% agreement, different languages), then by evidence (the same lines of the original). |
| `_demo.py` | 78 | the shared setup: the document, the ontology, `ScriptedModel`, the tagger, and `build(kind, model)`, which calls `build_extractor(<mode>.yaml, ...)`. |

**One file per mode is for this lesson only.** A real deployment keeps one `ladygraph.yaml` and changes `extractor.kind`; sections a mode does not use are read and ignored. For a single run, `LADYGRAPH_EXTRACTOR=ner` overrides `kind` without editing the file. The lesson passes stand-in models in code (`llm=`, `tagger=`), and those win over the model paths written in the files, so the files show a realistic config while the script stays offline.

## Run it

```bash
PYTHONPATH=. python tutorial/09_extractor_modes/hello_modes.py
PYTHONPATH=. python tutorial/09_extractor_modes/hello_compare.py
```

For a real run, drop the `llm=` and `tagger=` arguments in `_demo.py`'s `build`: the models named in the YAML are then built from it (paths are read from the folder of the file). More settings are in `docs/CONFIG.md`.

## Good to know

- The scripted numbers (calls per mode) show the shape of the cost, not real timings. The only real run so far was `translate_ner` with a local Gemma E2B and GLiNER on 3 chunks: 172 s and 35 model calls. The other modes were not timed on real documents.
- `ner` and `translate_ner` find relations with one extra call per document, and only when two or more concepts were found.
