# Index and search: a worked example on the real finance documents

Two scripts to read and run. They show how the pieces of LadyGraph fit together, in the order you would use them.
Each one prints what it is doing, so you can check the logic by reading the output.

```bash
source .venv/bin/activate                              # any environment with the dependencies installed
bash tutorial/12_retrieval/run.sh build      # 1. read documents, build the index (a few minutes)
bash tutorial/12_retrieval/run.sh search     # 2. ask questions of it (seconds)
```

You need Postgres (`PG_DB_URL`), a Gemma endpoint (`GEMMA_URL`), a Clef endpoint (`CLEF_URL`), and the EmbeddingGemma file in
`utils/embedding_model/` (set `EMBEDDING_MODEL_PATH` to use another place). The Modal endpoints sleep when idle, so the first call can take a few minutes.

## Options: Google Vertex AI instead of Modal and the local model

```bash
bash tutorial/12_retrieval/run.sh build --llm vertex --embedder vertex   # Gemini reads, Google embeds
bash tutorial/12_retrieval/run.sh search --decider vertex                # Gemini decides
```

| Option | Choices | What it changes |
|---|---|---|
| `build --llm` | `gemma` (default, Modal) or `vertex` (Gemini) | which model reads the documents |
| `build --embedder` | `litert` (default, this machine) or `vertex` (a Google embedding model) | which model makes the vectors |
| `search --decider` | `clef` (default), `lite`, `lexical`, or `vertex` (Gemini rates the options) | who makes the choices while searching |
| `search --embedder` | `litert` or `vertex` | normally not needed: the build's folder name ends with its embedder and search reads it there |

- **Sign-in:** the Vertex options use your Google login (`gcloud auth application-default login` once). The project comes from the
  environment variable `VERTEX_PROJECT` (or `GOOGLE_CLOUD_PROJECT`), and the models are constants at the top of each script (`VERTEX_LLM`, `VERTEX_EMBEDDER`). Each
  model works only in some regions: `gemini-embedding-001` in `us-central1`, the Gemini model in `global` (see `docs/INTERFACE.md`).
- **Search and build must use the same embedder.** Vectors from two models cannot be compared. A mismatch does not
  fail: search re-embeds the stored text on the fly, which is slower.
- **Vertex builds take longer** (415 s for the four documents, against 229 s with Gemma on Modal, one run each).


## The parts and where they live

| Part | What it does | Code |
|---|---|---|
| **Source** | reads documents out of a system and hands over passages | `sources/sql.py` (`SqlSource`) |
| **Ontology** | the allowed concept types and relations | `core/ontology.py`, `tutorial/08_extractors/ontology.yaml` |
| **LLM** | reads a document and answers in a fixed JSON shape | `llm/` (`create_client`) |
| **Embedder** | text to vector, to rank contexts and choose starting points | `embedding/` (`LiteRtEmbedder`) |
| **Extractor** | turns one document into concepts, quotes, relations and contexts | `extractors/llm_okf.py` |
| **Store** | holds the index, on disk, in a graph database | `stores/ladybug.py` (`LadybugStore`; `stores/memory.py` is the in-memory twin used by tests) |
| **run_update** | the update loop: read what changed, extract, check, apply | `core/pipeline.py` |
| **Decider** | reads a question and some options and says which fits | `decision/` (`SystemOneDecider`, `DecisionLiteDecider`, ...) |
| **Searcher** | entry, route, judge, hops, resolve | `retrieval/searcher.py` |
| **Resolver** | turns an evidence pointer back into the real words | `sources/resolver.py` |

## Three ideas to hold on to

1. **The index never stores document text.** A concept holds *evidence*: a passage address, a start, a length and a
   fingerprint of the exact words. To see the words, search *resolves* the evidence by reading the source again.
   If the words changed, the fingerprint no longer matches and the hit is dropped.
2. **Contexts are a tree of topics, concepts are equal.** Concepts do not contain each other. A concept sits in one
   context, and contexts nest. Search walks the tree from the top and judges concepts inside the contexts it reaches.
3. **Vectors choose where to start. A decision model decides.** The embedder only picks starting places at each
   depth. Every choice between topics, and between concepts, is made by the decider reading the question together with
   the options. When nothing fits, "none of these" wins and the search returns nothing.

## The database

The index lives in LadybugDB, a graph database that is one file on disk (`index.lbdb`; the engine also keeps small `.wal` files beside it while it runs). What to know when you read the output:

- **One document is one transaction.** Every document is saved with a single all-or-nothing write. If the process dies
  half way, the database holds the document completely or not at all. This matters because the saved version record
  tells the next update "this document is done", so it must never be saved without its concepts.
- **Every build is a new folder**, so you can compare builds (the extraction is not repeatable, see below). Step 2 opens
  the newest, or any other with `--build`.
- **Relations are rows, with graph edges derived from them.** A relation can name a concept that does not exist yet,
  so the row is the truth. For every relation whose target exists, the database also keeps an edge, so a search can
  walk the graph. Step 1 checks that the two agree.
- **Readers and writers.** Step 1 writes the file (one process). Step 2 and the benchmark open a build **read-only**, so
  several can read the same build at once and it is never changed. Do not start a step 1 build into a file that a
  search is reading: the engine does not stop it, and its docs say never to do both.
- **Reusing an older build.** `open_index(<build folder or file>)` opens it read-only and leaves it byte-identical, so an old
  build can be searched again without rebuilding. Do not open an old file for writing unless you mean to upgrade it: a
  plain read-write open by a newer Ladybug engine rewrites it, and older engines then refuse it.
- **Searching an index on a server.** `search --server grpc://host:50051` reads the index over Arrow Flight from
  `ladybug-flight-server` instead of a local file (read-only; see `docs/PROGRESS.md`, "Serving an index over Arrow Flight").
  Start the server on a **copy** of a finished build, with a server built on the same Ladybug version as the Python
  `ladybug` package. If the server has a token, add `--token <token>` (or set `LADYGRAPH_READ_TOKEN`).
- **Building on a server.** `build --server grpc://host:50051 --token <write token>` saves the index on the server instead of a
  local file. This needs our build of the server, which has the `transaction` action (`--write-token <token>`). Each document is
  still saved as one transaction. The server keeps the index between runs, so running the build again is an update: unchanged
  documents are skipped and cost no LLM calls (checked: a second run made 0 calls and applied nothing). If the server's index
  already holds vectors from a different embedder, the script warns, because search can use only one.
- Build folders are under `.cache/`, which is git-ignored.

## Files

| File | |
|---|---|
| `01_build_index.py` | step 1, build the index into a new folder `.cache/builds/<date-time>/` holding `index.lbdb`, or save it on a server (`--server <grpc://...> --token <write token>`) |
| `02_search.py` | step 2, open a build (read-only) or a server and search it (`--ask`, `--decider clef\|lite\|lexical\|vertex`, `--build <folder>`, `--server <grpc://...>`, `--token`) |
| `run.sh` | runs either step |

The automated version of the same flow is `tests/test_real_finance.py`. It is skipped unless `LADYGRAPH_LIVE=1`.

## What to expect from real documents (measured, not promised)

These come from running the two steps and the live test on the four real documents above. They are limits of the
models used today, not of the design, and they are the reason the thresholds in `SearchConfig` are marked untuned.

- **The extraction is not repeatable.** Three builds of the same four documents at temperature 0 gave 67, 73 and 70
  concepts, different context names (for example "Khung pháp lý" once and "Cơ sở pháp lý" another time), and 12, 25 and
  25 relations. A concept that one build finds, another can miss. Expect the answers to vary a little between builds.
- **No `rule` concepts were extracted in any of the three builds I inspected.** Gemma E4B turned limits, units and documents into concepts, but not
  sentences such as "every over-limit payment needs approval". Questions whose answer is such a sentence come back
  without it. That is an extraction problem, to fix in the prompt or with a stronger model.
- **Facts can land in the wrong concept.** "Khối Khách hàng Cá nhân" was extracted as a `body` whose *description*
  holds the 15 million limit, and not as a `limit`. Search still finds it, but not always first.
- **"None of these" is not a reliable gate yet.** On the first build, four of the five answerable questions found their
  fact in the top three hits and the off-topic question correctly returned nothing. On the two builds made by the live
  test, the same off-topic question returned weak hits (scores 0.4 to 0.5) from a small context of legal-basis
  documents. The score threshold, and the weight given to starting places chosen by vector alone, need tuning on the
  232 evaluation questions.
- **The first search after a pause is slow.** Modal stops idle containers; waking Clef took about two and a half minutes
  once. The script now wakes it first. Warm searches take two to three seconds.

What did hold in every build: every concept has evidence, every piece of evidence resolves to exactly its quoted
words, no document text is stored in the index, an unchanged update makes no LLM call, access labels and facets are hard
limits, and every hit carries a path and an evidence id. Those are the strict tests in `tests/test_real_finance.py`.
