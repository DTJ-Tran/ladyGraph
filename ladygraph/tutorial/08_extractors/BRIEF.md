# Lesson 8: extractors and the LLM client

**What you learn:** an *extractor* turns one Document into concepts with evidence, relations and contexts. Here you first call a model directly, then run the whole path: source, extractor, validation, store.

**Needs:** a Postgres database (`PG_DB_URL`) for the first two scripts, and a Gemma endpoint (`GEMMA_URL`). `hello_llm_gemini.py` needs a Google Cloud project and `gcloud auth application-default login`.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_llm_gemini.py` | 36 | **start here.** Asks Gemini on Vertex AI one question through the project's `LlmClient`, with a typed answer. |
| `hello_llm_concept.py` | 101 | calls a Gemma endpoint directly: reads documents from the SQL source and asks for the concepts each states, a few at a time. |
| `hello_extract.py` | 63 | the live run: `SqlSource` → `LlmOkfExtractor` → validate → `InMemoryStore`, on the shortest documents. |
| `ontology.yaml` | 109 | the sample ontology: the concept types and relations an extractor may use. |
| `sql_source.yaml` | 106 | the SQL source config the scripts read (same as in lesson 3). |
| `run.sh` | 2 | runs `hello_extract.py`. |

## Run it

```bash
PYTHONPATH=. python tutorial/08_extractors/hello_llm_gemini.py
PG_DB_URL=... GEMMA_URL=https://<your-endpoint> bash tutorial/08_extractors/run.sh
```

## Good to know

- The prompt in `hello_llm_concept.py` is written for one deployment (finance policy text). The current SDK takes the wording from the `prompt:` section of `ladygraph.yaml`; see `docs/CONFIG.md`.
- It is one line over the 100-line target.
