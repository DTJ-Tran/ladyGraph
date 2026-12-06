# Tutorial: learn ladyGraph one module at a time

A learning space for a new developer. Each lesson is a folder with small, readable scripts and a `BRIEF.md` that says what the lesson teaches, what it needs, and what each file does. Read the brief first, then run the script.

## How to run a lesson

From the `ladygraph/` folder (the package folder), with the package installed (`pip install -e ..` from the project root):

```bash
PYTHONPATH=. python tutorial/01_core/hello_core.py
```

Scripts that call a service read its address from an environment variable (see `.env.example` and the main README). None of them write a key into code. Lessons 3, 5, 6, 7, 9 and 13 need no service at all: they run on scripted stand-ins, and a few switch to a real local model with an environment variable.

## The lessons, in order

| # | lesson | what the module is for | runs with nothing but Python? |
|---|---|---|---|
| 1 | [`01_core`](01_core/BRIEF.md) | the vocabulary: addresses, normalization, fingerprints, concept and evidence | yes |
| 2 | [`02_embedding`](02_embedding/BRIEF.md) | turning text into vectors and ranking passages | needs the embedding file |
| 3 | [`03_llm`](03_llm/BRIEF.md) | one interface for any model: Gemini, a gateway, a local file | yes (a scripted stand-in) |
| 4 | [`04_sources`](04_sources/BRIEF.md) | reading a database, config or markdown into Documents | `hello_flat_sources.py`: yes |
| 5 | [`05_chunking`](05_chunking/BRIEF.md) | cutting long, messy text into passages with a heading path | yes |
| 6 | [`06_ner`](06_ner/BRIEF.md) | finding labelled terms in milliseconds with a tagger (GLiNER) | yes (a stand-in tagger) |
| 7 | [`07_translation`](07_translation/BRIEF.md) | translating with positions, escalating to a stronger model, checking, and a local-model vs Claude experiment | yes (stand-ins; real models need the *Dependencies* in its `BRIEF.md`) |
| 8 | [`08_extractors`](08_extractors/BRIEF.md) | calling a model, then Document to concepts with evidence | needs a model endpoint and a database |
| 9 | [`09_extractor_modes`](09_extractor_modes/BRIEF.md) | the three ways to extract concepts, side by side, and how to compare them | yes |
| 10 | [`10_stores`](10_stores/BRIEF.md) | writing the index to a Flight server safely | needs the server binary |
| 11 | [`11_decision`](11_decision/BRIEF.md) | choosing between options with a decider | `hello_decisionLite.py`: needs the embedding file |
| 12 | [`12_retrieval`](12_retrieval/BRIEF.md) | the whole system: build an index, search it, time it | needs a database, a model and the embedding file |
| 13 | [`13_authoring`](13_authoring/BRIEF.md) | the term-list builder: candidates, a safe agent answer, a search that cannot leak, approval | yes (a scripted agent) |

A suggested path: 1, 3, 4, 5, then 6 and 7, then 9 (it puts 3 to 7 together), then 8, 10, 11 and 12 when you have the services. Lesson 13 is a side tool: read it after 7, since the term lists it builds are what the translator uses.

## About script length

The goal for a lesson is a script under about 100 lines that a beginner can take in at once. Lessons 3, 5, 6, 7, 9 and 13 meet it (a test checks). The older files were moved here as they were, and seven are longer: `01_build_index.py` (291), `hello_core.py` (262), `02_search.py` (215), `03_bench_search.py` (159), `hello_flat_index.py` (143), `hello_embedder.py` (123) and `hello_llm_concept.py` (101). Each brief says so where it applies.
