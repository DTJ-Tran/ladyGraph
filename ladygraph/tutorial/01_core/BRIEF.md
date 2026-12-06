# Lesson 1: the core data model

**What you learn:** the vocabulary every other module speaks. An *address* names a place in a source, *normalization* makes text comparable, a *fingerprint* lets the index point at words without storing them, and a *Concept* holds *Evidence* (a position and a fingerprint, never text). It also touches the ontology, contexts, validity, merging, queries and the update loop.

**Needs:** nothing. No model, no network, no database.

## The data you work with

All lessons use one sample: **"Quyết định 211"**, a fictitious Vietnamese finance policy on expense limits. Pretend its text was extracted from a PDF file in a bucket; no real PDF is read, the extracted text is written into the lessons as strings. The question it answers is *"how much can we spend entertaining clients?"* (at most 70% of budget).

```
Document (the source PDF, as extracted)
 └─ Passage "Điều 5"  client entertainment limit
 └─ Passage "Điều 6"  conference cost cap
      Evidence: the words "tối đa ≤ 70% so với dự toán" in Điều 5 (position + hash, no text)
      Concept:  the term "Chi phí tiếp khách" that cites that Evidence
```

`sample_data.py` builds these once. Each lesson opens with a **DATA CONTEXT** note saying which part of the sample it uses.

## Files

| file | lines | data you work with | what you learn |
|---|---|---|---|
| `sample_data.py` | 91 | builds the Document, 2 Passages, Evidence and Concept | the shared sample |
| `01_address_normalize.py` | 27 | a bucket path and one messy OCR sentence from Điều 5 | `address`, `normalize`: addresses, faithful text, fingerprints, `locate` |
| `02_model.py` | 31 | the finished objects from `sample_data.py` | `model`: Document, Passage, Evidence, Concept; Evidence surviving a text shift |
| `03_ontology.py` | 29 | a tiny YAML schema (term, article, document; DEFINES, AMENDS, PART_OF) | `ontology`: allowed types and relations, who may assert them |
| `04_registry.py` | 51 | a context tree (Chi phí → Tiếp khách, Hội nghị; Nhân sự) with fake 3-number embeddings | `registry`: placing a word in its context |
| `05_validity.py` | 28 | only dates: published, effective, expiry, a replacement | `validity`: validity periods and the next boundary |
| `06_merge.py` | 44 | one Concept followed through its life | `merge`: created, updated, deleted, deprecated, merged |
| `07_query.py` | 35 | the question "tiền tiếp khách tối đa bao nhiêu?" | `query`: Query and Hit |
| `hello_core.py` | 14 | none | runs all the lessons in order |

## Run it

From the `ladyGraph/` folder (the one holding `pyproject.toml`):

```bash
PYTHONPATH=. python ladygraph/tutorial/01_core/hello_core.py          # all lessons
PYTHONPATH=. python ladygraph/tutorial/01_core/04_registry.py         # one lesson
```

Most examples are commented out. Uncomment one block at a time as you read, and run it again.

## Good to know

- The policy is fictitious sample data, and the PDF it "comes from" does not exist. Nothing here is a real decision.
- Every file is under 100 lines. Start with `sample_data.py` and `02_model.py` for the first idea.
