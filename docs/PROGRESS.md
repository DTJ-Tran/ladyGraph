# LadyGraph progress

Last updated 2026-12-06.

Names of the organization, its internal systems and its documents were replaced with fictional ones (the bank is "Example Bank", abbreviated EXB) so that this file can be public. Measurements and decisions are unchanged. The real export used for some measurements was replaced by a synthetic stand-in (`tutorial/04_sources/flat/domain-config.example.json`), so those numbers can no longer be reproduced from this repository.

LadyGraph is a knowledge-graph index over policy documents. It stores pointers to the text (evidence) and never the text itself.

Run the tests in an environment with all dependencies installed. The older tests import both `core.*` and `ladygraph.core.*`, so give both on the path: `PYTHONPATH=<ladyGraph>:<ladyGraph>/ladygraph python -m pytest tests -q`.

On 2026-12-06, with no Flight server binary on the machine: **742 passed, 98 skipped, 50 failed**. All 50 failures are older tests and none touch the code added since 2026-11-30 (the 10 files added since give 154 passed and 5 skipped, and the tutorial tests 23 more). They were attributed from the error text, not by running a clean checkout (there is no git history here):
- 33 are the known legacy set: `test_declared` 17, `test_llm_okf` 11, `test_reading` 4, `test_lexicon_concepts` 1 (a class imported under two module names compares unequal).
- 10 in `test_ladybug_flight`: some cannot connect, because there is no server binary. The rest raise exactly the `StoreError` they expect (a nan, a control character, a dict, a missing `$scope`), but as `ladygraph.stores.reads.StoreError`, while the test imports `stores.reads.StoreError`, so `pytest.raises` does not match: the same two-module-names cause. Read from the test's imports and the error text.
- 4 in `test_store_contract` (the same two-module-names cause: `DocVersion` and `Concept` compare unequal), 1 in `test_llm_judge` (the same), 1 in `test_ladybug_store` (it reads `ladyGraph/stores/ladybug.py`, a path from before the package moved one level down), 1 in `test_runner` (`KeyError: 'finance'` after a `Contribution` validation error; the test imports `core.*`, so it is most likely the same cause, but it was not confirmed).

On 2026-11-30, with a patched server build, the count was 534 passed and 13 skipped. The skips need live endpoints or model files.

The Flight tests need a `ladybug-flight-server` built on the same engine version as the installed `ladybug` package. Set `LADYBUG_FLIGHT_SERVER=<path>`, or use the one in `<utils>/ladybug-adbc-rs/target/release/`. Without a server those tests skip.

## What is built

| Area | State | Where |
|---|---|---|
| Data model: Concept, Evidence, Relation, Context tree, pins, document versions | done | `core/` |
| Ownership and merge rules (a unit owns its evidence and relations, not the concepts) | done, tested | `core/merge.py` |
| Update loop: read changed documents, extract, validate, apply | done | `core/pipeline.py` |
| Extractor (Gemma E4B reads a document and proposes concepts, quotes, relations and contexts) | works, see open problems | `extractors/llm_okf.py` |
| LLM client sign-in with a Gemini API key, or Vertex AI with your default login or a service account. A config holds no secrets, and a misspelt field is an error | default login run live, service account tested offline only | `llm/base.py`, `llm/auth.py`, `llm/adk.py`, `docs/INTERFACE.md` |
| Embedder interface and LiteRT EmbeddingGemma adapter | done | `embedding/` |
| Embedder on Vertex AI (Gemini and text-embedding models; default login, API key or service account) | done, run live on 3 models | `embedding/vertex.py`, `llm/auth.py` |
| Decision layer: DecisionLite, LLM judge, Clef (`/v1/systemone`), lexical, fake, composite | done | `decision/` |
| Hello-world scripts for readers: embedder (LiteRT, Vertex), DecisionLite, LLM judge (Gemma, Vertex) | done, run | `tutorial/02_embedding/hello_embedder.py`, `tutorial/11_decision/hello_*.py` |
| Searcher: entry by vector, route, judge, relation hops, resolve | done, thresholds untuned | `retrieval/searcher.py` |
| Prompt wording as config (`prompt:`): domain, languages, skip list, one example; no domain is written in code | done, tested | `extractors/prompt.py`, `docs/prompt.example.yaml` |
| LiteRT LLM client for a local `.litertlm` model: typed answers by constrained decoding, plain text (`complete_text`), repair, one call at a time | done, run with Gemma E2B | `llm/litert.py` |
| Span tagger interface (`SpanTagger`), word windows for fixed-size models, spans to candidates, and GLiNER on LiteRT with its own tokenization (no torch) | done; load about 8 s instead of 26 s; inputs identical to the `gliner` package (see below) | `ner/` |
| Term-list builder: Claude Code as the agent behind a gateway you run, term-only search, proposed vs approved entries | done, tested with fakes; the gateway is outside this repo | `authoring/` |
| Chunker for long, loosely structured text (heading ranks, stamps, table repair, review flags), as `chunking:` on a markdown source | done; reproduces the experiment's 88 of 88 chunks on the one real document | `chunking/`, `sources/markdown.py` |
| Aligned translation (segments with offsets), escalation across models with a check, verification by a second model, term hints | done; aligned translation run with Gemma E2B, the rest tested with fakes | `translation/` |
| Extractor flag `extractor.kind`: `llm_okf` (default), `ner`, `translate_ner`; `build_extractor`; relations step for the tagger kinds; `compare_extractors` | done; only `translate_ner` run on real chunks | `extractors/config.py`, `build.py`, `ner_extractor.py`, `translate_ner.py`, `compare.py` |
| One file to point at: `ontology:` and `glossary:` keys, paths relative to the config file | done | `project.py`, `docs/CONFIG.md` |
| Tutorial for new developers, one lesson per module, each with a `BRIEF.md` | done; 13 lessons in learning order (core, embedding, llm, sources, chunking, ner, translation, extractors, extractor modes, stores, decision, retrieval, authoring), listed in `tutorial/README.md`. Lessons 3, 5, 6, 7, 9 and 13 run offline on stand-ins, and `tests/test_tutorial_lessons.py` runs them | `tutorial/` |
| Source resolver (reads live text back and drops stale evidence) | done | `sources/resolver.py` |
| In-memory store (the reference for tests) | done | `stores/memory.py` |
| LadybugDB store (embedded, one writer, all-or-nothing saves, can be opened read-only) | done, see below | `stores/ladybug.py` |
| Read side shared by every Ladybug store, with no engine imported | done | `stores/reads.py` |
| Store over a Ladybug Flight server. It is read-only by default, and `read_only=False` lets it save through the server's `transaction` action. Reads are parity-tested against the embedded store | done, tested against the real server (see "Writing over Flight") | `stores/ladybug_flight.py` |
| Save planning. A save is planned first (reads only, ending in the exact list of statements) and then run. The embedded and the Flight store run the same plan | done | `stores/plan.py` |
| Our build of the Rust Flight server: `transaction` action, bound parameters, tokens, size limit, read-only plain queries | done, built on `lbug` 0.23.1, 5 Rust tests | `../ladybug-adbc-rs/src/ladygraph.rs` |
| `open_index`, one call for a `grpc://` address, an index file or a build folder | done | `stores/index.py` |
| Demo that builds into a database and then searches it, with Vertex AI options (`--llm`, `--embedder`, `--decider vertex`) | done, run live | `tutorial/12_retrieval/` |
| Latency benchmark with p50 and p95 per decider (`run.sh bench`) | done, one run (see below) | `tutorial/12_retrieval/03_bench_search.py` |
| Real-data test on the finance documents | done, runs with `LADYGRAPH_LIVE=1` | `tests/test_real_finance.py` |

## LadybugStore (`ladybug` 0.23.1)

All the store tests (fault injection at every statement, `kill -9`, the escape rule, the contract tests) pass on `ladybug` 0.23.1. The safety facts below were first measured on the old `real_ladybug` 0.15.3.

- **One document is one transaction.** The version record is saved in the same transaction as the concepts, because the next update trusts it. This is tested by failing at every statement, by a database error, and by `kill -9` at four points.
- **Relations are rows, with derived `RELATES` edges.** The rows are the truth, and an edge exists for each row whose target exists. Creating an edge to a missing node silently creates nothing, and `DETACH DELETE` of a concept removes the edges that point at it (both measured). So every change to a concept rebuilds the edges around it in the same transaction. `check_edges` finds drift, `rebuild_edges` repairs it, and `related()` queries it.
- **Schema version 2.** Opening a version 1 database builds the edges from its rows. A newer version is refused.
- **A driver hazard is fixed.** The driver re-parsed text that looks like a list or a map. Every text parameter now goes through an escape rule (a `~` prefix).
- **Contract tests** run on every store (`tests/test_store_contract.py`), and each one ends with an edge-consistency check. The database-only tests are in `tests/test_ladybug_store.py`.
- Measurements and the decisions behind them are in `docs/DATA_STRUCTURE.md`, sections 9.2 to 9.4.

## Serving an index over Arrow Flight

```
BUILD (batch, one machine)          PUBLISH                    SERVE
01_build_index, LadybugStore   -->  copy the finished    -->   ladybug-flight-server --db <file>
embedded, one writer,               file to the server               ^  Arrow over gRPC
all-or-nothing saves                (a numbered build)               |
                                                              LadybugFlightStore  <--  Searcher
```

`LadybugFlightStore("grpc://host:50051")` reads exactly what `LadybugStore` reads, with the same code. A parity test (`tests/test_ladybug_flight.py`, 39 tests, run against the real server) checks that every concept, context, version, pin and edge is identical. It includes text with quotes, newlines, `[`, `~`, comment markers and an injection attempt.

**Why the stock server cannot be written to directly.** These facts were measured on it (`ladybug-adbc-rs`, unchanged).
- A write without `RETURN` ran 3 times through ADBC and 2 times through plain Flight. With `RETURN` it ran once.
- Every request has its own connection, so a transaction cannot span requests. A `ROLLBACK` alone answers "No active transaction". One request holding `BEGIN; ...; COMMIT` is atomic, but when it failed the server still answered "ok".
- Parameters cannot be bound. ADBC answers "Unknown statement option bind_by_name", and an unbound `$n` silently finds nothing. So values are written into the query text. Strings are quoted with `\\` and `\'` escaped (the doubled-quote form does not work), control characters are refused, and a `$name` without a value is an error.

Our all-or-nothing save needs all three, so a save cannot be sent as plain queries. Our build of the server adds an action for it (see "Writing over Flight" below).

**A hole found by a test.** A check that a query starts with `MATCH` does not make it read-only, because `MATCH (n) DETACH DELETE n` passes it. The client-side guard now cuts out quoted values and then refuses any write or admin keyword, `;`, backtick, double quote and comment. It is tested with 25 write forms, and titles that merely contain `DELETE` still pass.

**The server returns NULL as an empty value.** Its Arrow export turns a NULL string into `''` and a NULL list into `[]`, although the data really holds NULL. Over Flight, `resource`, `merged_into`, `embedding`, `stale_after` and `parent` are put back to `None`, because an empty value is never valid for them. Without this a top-level context would lose its `None` parent.

**Speed.** One small query takes 0.9 ms through plain Flight, 2.2 ms through ADBC with the connection kept open, and 4.7 ms through ADBC with a new connection each time. `concepts_in` for 56 concepts with their 768-number vectors takes 47 ms through the store.

**Login and encryption.** The stock server has neither. Our build has bearer tokens (see below) and refuses to listen on a non-loopback address without one. It still has no TLS, so put a TLS proxy in front. The client supports `tls_root_certs`.

**Building the server.** The upstream guide supports Linux and Docker only. Its `.cargo/config.toml` forces a prebuilt Linux `liblbug` and `icebug`, so on a Mac the build fails with `lbug.h not found`. On a Mac, rename that file (or copy the repo without it) and run `LBUG_BUILD_FROM_SOURCE=1 cargo build --release --no-default-features --bin ladybug-flight-server`. It compiles the whole C++ engine, which took 27 minutes the first time here. The binary loads Homebrew OpenSSL 4. The crate version in `Cargo.toml` must match the `ladybug` Python package, and it is `lbug = 0.23.1` now.

### One engine version, and reusing prior index files

| Engine | Storage version |
|---|---|
| `real_ladybug` 0.15.3 (the old Python package, no longer used) | 40 |
| server built on `lbug` 0.22.3 | 49 |
| `ladybug` 0.23.1 (the Python package now) and the rebuilt server | 53 |

A newer engine opens older files, and the first write by a newer engine upgrades the file for good, after which an older engine refuses it. The two Python packages cannot be imported in one process. Measured on 0.23.1:
- A read-only open (`open_index(path)`, the default) of a version 40 file, and of the latest real build (version 47), reads correctly and leaves the file byte-identical.
- A server that only reads a version 40 file also leaves it byte-identical.
- A plain read-write open with no save rewrote the version 40 file to 53, and `real_ladybug` then refused it.
- The 0.22.3 server cannot start on a version 53 file ("Database file version: 53, Current build storage version: 49").

To reuse a prior build, open it with `open_index(path)` (read-only) or through the server, and keep a copy before opening it for writing. The engine does not stop a writer from opening a file that a reader has open. A read-write open succeeded next to a read-only store in another process, although the engine's docs say never to do both. Do not build onto or upgrade a file that a search is reading.

## Writing over Flight (the `transaction` action)

`LadybugFlightStore(uri, read_only=False, headers={"authorization": "Bearer <write token>"})` is a full `GraphStore`, so `run_update` can use it and an index can be updated from another machine. `open_index(addr, read_only=False)` opens the same store. On an empty server it creates the schema. Read-only stays the default.

### How a save works

The logic stays in Python, and the server only executes.
1. The client reads the index revision first, then reads what it needs, then plans the exact list of statements and their parameters (`stores/plan.py`). The merge rules are still only in `core/merge.py`.
2. It sends the list as one `transaction` action: `{"check": {"query", "equals": <revision>}, "statements": [{"query", "params"}]}`.
3. The server runs the list once, on one connection, between BEGIN and COMMIT, with bound parameters. If a statement fails, it rolls back and answers with an error that names the statement, never "ok". If the check fails because another writer saved since, it writes nothing and the client plans again from the new state, up to 6 attempts. A lock in the server makes writers take turns.
4. The embedded store runs the same plan in its own transaction, so the two stores cannot disagree about what a save does.

### Server changes

These are in `ladybug-adbc-rs`: the new `src/ladygraph.rs`, plus small edits to `server.rs`, `main.rs` and `Cargo.toml`.
- The `transaction` action above. Parameter values are typed from JSON, with `{"$null": "STRING"}` and `{"$list": "DOUBLE", "values": []}` for what JSON cannot say.
- `--read-token` and `--write-token`. A read token reads, and the write token reads and writes. Tokens are compared in constant time. The server refuses to listen on a non-loopback address with no token unless `--insecure-no-auth` is given.
- `--max-message-mb`, default 256. The stock limit is 4 MB, and a save with 300 vectors is about 4.5 MB.
- Plain queries are read-only unless `--allow-raw-writes` is given, which restores the old behaviour.
- Engine `lbug` 0.23.1, and `serde_json` with `float_roundtrip`.

### Tests

- 41 store contract scenarios run on the Flight store with a login token, and give the same results as the in-memory and embedded stores.
- 13 tests of the action on the wire cover: a write runs once, bound parameters (including hostile text and typed NULLs), rollback with a real error, the revision check, refused plain-query writes, refused file reads and writes, a 20 MB request, 6 concurrent writers with none refused, tokens, and the no-login refusal.
- 8 store-level tests cover: two writers never lose a save, a stale plan is refused and re-planned, a 4.5 MB save reads back exactly, an index built through the network equals one built in a file, drop, a wrong login, and read-only.
- 5 Rust unit tests.

### Bugs the tests found, all fixed

- **A lost update.** The planner read the revision at the end of planning, after the concepts. A writer that committed in between made the plan carry the new revision with old data, so the check passed and a save was lost. The two-writer test failed 4 times in 6 with that order and 0 times in 20 with the revision read first.
- **Floats came back one digit off.** `serde_json` parses floats inexactly by default, and 75 of 768 values in a vector changed in the last digit. The `float_roundtrip` feature fixes it, and vectors now come back bit for bit.
- **A plain read query could read and write files on the server.** The engine counts `LOAD FROM '<file>'` and `COPY (...) TO '<file>'` as reads, so `is_read_only()` let them through, and a file was created. The plain path now cuts out quoted values and refuses `LOAD`, `COPY`, `EXPORT`, `IMPORT`, `ATTACH`, `INSTALL`, writes, `;`, comments, and any `CALL` except `show_tables`, `table_info`, `db_version` and `show_connection`.
- **A revision conflict escaped as a raw error.** pyarrow raises the gRPC codes "invalid argument" and "failed precondition" as `ArrowInvalid`, not `FlightError`, so the client did not catch a conflict. It does now.

### Not done, or not tried

- The server has no TLS (use a proxy) and no roles beyond read and write.
- `--allow-raw-writes` still has the old double-execution problem. It is off by default.
- The repo's own Rust integration tests (`tests/*.rs`, which use the stock plain-write path) and its Docker build were not run. The supported deployment is still Linux and Docker, with `lbug` matching the Python `ladybug` package.
- The build script can save on a server (`build --server grpc://host:50051 --token <write token>`) and was run that way end to end: 4 documents saved as 4 transactions, edges consistent, reconnecting gave identical data, and a second run was a pure update with 0 LLM calls. Search and the benchmark take `--server` and `--token` too.

## The demo (`tutorial/12_retrieval/`)

```bash
# activate the Python environment that has the dependencies installed, then:
bash tutorial/12_retrieval/run.sh build     # new folder .cache/builds/<date-time>/ with index.lbdb, a few minutes
bash tutorial/12_retrieval/run.sh search    # opens the newest build; --build <folder>, --ask, --decider
```

The Vertex options are `build --llm vertex --embedder vertex` and `search --decider vertex`. Search opens a build read-only (`open_index`) and takes the embedder from the model recorded on the stored vectors. `search --server grpc://host:port` searches an index served over Flight instead. Details are in `tutorial/12_retrieval/README.md`.

| Build | LLM and embedder | Concepts | Relations | LLM calls | Time | Notes |
|---|---|---|---|---|---|---|
| 20261130-005133 | Gemma on Modal, LiteRT | 67 | 12 (12 edges) | 77 | 229 s | no `rule` concepts |
| 20261130-101449-vertex | Gemini, Vertex embeddings | 62 | 17 (17 edges) | 72 | 415 s | 7 `rule` concepts; 76 of 76 pieces of evidence resolve |

For both builds, a rerun made no LLM calls and no saves, and a closed and reopened database matched exactly. Each was one run, and extraction is not repeatable, so this does not show that Gemini extracts better. With the Vertex build, the question "does spending over the limit need approval?" returned the right `rule` at score 0.91. Both build folders were deleted afterwards. Only `20261130-105318-vertex` is left in `.cache/builds`.

## Search latency by decider (2026-11-30, one run)

The command was `bash tutorial/12_retrieval/run.sh bench --build 20261130-101449-vertex --rounds 5`. That build folder no longer exists, so rerunning needs a new build. The run used 7 questions 5 times, so 35 searches per decider. The deciders took turns on each question, and the warm-up call is not counted.

| Decider | p50 | p95 | max | decider calls per search |
|---|---|---|---|---|
| `lite` (DecisionLite, local) | 1.2 s | 3.9 s | 4.0 s | 4.7 |
| `clef` (Modal) | 4.0 s | 5.1 s | 6.7 s | 3.7 |
| `vertex` (Gemini as a judge) | 13.2 s | 22.7 s | 27.5 s | 4.4 |

- The warm-up took 8.7 s for Clef, 1.0 s for DecisionLite (after its one-time `prepare`) and 17.2 s for Vertex. Setup took 27 s.
- With 35 samples, p95 is the second-slowest search. Use `--rounds 20` or more for a stable figure.
- The run was not controlled. Nobody checked whether anything else was using the machine or network. All three deciders used the Vertex embedder for the question. Dividing total time by calls gives about 3 s per decider call for the Vertex judge and about 1 s for Clef.
- Quality is not measured here. Vertex returned no hit on 5 of 35 searches. That equals the number of rounds, so it is probably one question each round, most likely the off-topic one, but this was not checked. The other two deciders always returned something, which is the weak-hits problem in open problem 1.

## Config and markdown sources (2026-11-30)

Built: `sources/flatten.py` (Record, Flattener, normalizing, `EntryRule`, `FlatSource`), `json.py`, `pydantic.py`, `markdown.py`, `triage.py` (a Decider judges which fields are knowledge, one decision per field kind, saved to a file), and `combined.py` (several sources in one scope). Tests: `test_flat_sources.py`, `test_triage.py`, `test_combined_source.py`. The reference is in `INTERFACE.md`, "Flat sources".

One live run (`tutorial/04_sources/hello_flat_index.py`), on the sample blueprint and note in `tutorial/04_sources/flat/` (11 units):

| Part | Used |
|---|---|
| LLM | `gemini-3.5-flash` on Vertex AI, `asia-southeast1` (`gemini-3.8-flash` is not served there; `gemini-2.5-flash` also is) |
| Embedder, decider | EmbeddingGemma and DecisionLite, local |
| Store | the patched Flight server build, scratch database, read and write tokens |

Results, one passage per field (the default): all 11 units applied and none rejected, 49 LLM calls, 38 concepts and 20 relations. A second run changed nothing and made 0 calls. A fresh read-only client saw the same 11 documents and 38 concepts. Every hit resolved back to its live text as `confirmed`, through the source that owns it.

Same data with `passage: entry` (the whole entry as one passage): 29 concepts, 17 relations, 41 calls. Fewer fragments, but not a clear gain in search. Both runs are single samples from a model, so treat the difference as a hint.

What the run showed, and was not fixed:

- The extractor makes concepts out of values. `route: direct_rag` became a `body` named `direct_rag`, and a marker quote became a `routing` concept. This is the ontology and the prompt, not the flattening. The sample ontology (`flat/ontology.yaml`) says what a `body` is, but not that a system name is not one.
- Search does not know the question is about routing. "Where is a question about entertainment costs sent?" returned the policy note's concepts, not the routing rule. Config and policy text share one concept tree, and nothing tells search which kind the user wants. A `kind` facet (`facets={"kind": ...}`, from the `kind` metadata) is the obvious lever and was not tried.
- The topic `approval` ranked first for several unrelated questions in the first run. It came from a one-word passage (`topic_ids: approval`), which is another reason to prefer `passage: entry` for rules.
- Not run: Clef and the LLM judge as the triage decider, a pydantic source on the live `host_app` blueprint, and any real (not sample) configuration.

## Finding the knowledge in a blueprint (2026-11-30)

`sources/auto.py` and `signals.py` (`auto: {}` on a json or pydantic source; reference in `INTERFACE.md`, "Auto mode"). Tests: `tests/test_auto.py` (39), including a synthetic export of another domain (HR leave) and a shop config, so nothing in the code is specific to one blueprint. Every safety property was checked by breaking it and watching a test fail.

On a real domain export (`example-domain-config`, 106 leaves, 15 entries): 21 leaves kept, in 8 documents. Kept: the two route rules (label, keywords with `a & b` written as words, and the link to their document group), the three metadata vocabularies (document type, confidentiality, document group), the glossary term, the domain title and owner, and the role-and-scope block. Dropped: every threshold, switch, budget, interval and code word; the metadata fields that are only a label; the answer-style block (Gemini, `asia-southeast1`, read it as an instruction); the secret block; the system prompt (a copy of the blocks); and nothing else; the contact e-mail inside the role block stays in its text as context (masking is opt-in). The model was asked about 2 texts, not 7 (names and short phrases are never asked about), and a later run reads the saved answers with no model and no project id.

The same export through the whole path (Gemini extraction, scratch Flight server, DecisionLite search, hits resolved to live text): 8 documents, none rejected, 37 LLM calls, 28 concepts and 12 relations; a second run made 0 calls. In Vietnamese: "which document group is incident reporting" returned the group first (0.86), "DP stands for" returned `Data Platform`, and the confidentiality question returned its levels. The same questions in English did worse, because the concepts are Vietnamese and DecisionLite reads English; translating the question is the caller's job (`llm/translate.py`).

Found and fixed on the way: an all-caps glossary term (`DP`) read as a code word and was lost; a position in a list (`0`) was treated as an entry id, so `[0, 1]` "referred" to it; the file path leaked into text as a label (`config.owner_unit`); an FAQ entry with no title field was named by its position.

Not solved:

- Keywords are not searchable. The route rules carry 13 and 16 keywords (`hồ sơ rfc`, `phiếu rfc`), and the extractor made concepts of only a few. "Where do RFC change requests go?" found nothing. Keywords and aliases are words of a concept, not concepts: `Concept.words` exists, and `extractors/declared.py` (empty) is the planned no-LLM path for it. That would also make config entries cost no LLM calls. This is the next step.
- A `level` type in the sample ontology fixed the confidentiality levels, which had been typed `rule`. The ontology still decides how a vocabulary value is typed, and that is domain work.
- Only one blueprint shape was tested for real. The thresholds (keep at 2, judge at 12 words) come from it and from two synthetic configs. Run `python -m sources.auto --file <config> --all` on a new domain and read the reasons before trusting it.
- Clef and the LLM judge were not compared as the text judge; only Gemini was used.

## Declared concepts and search by words (2026-11-30)

Built: `extractors/declared.py` (`DeclaredExtractor`, `DeclaredOrLlm`), `core/words.py` (the keyword matcher), `core/redaction.py`, `Declared` on `Document`, declaring in `AutoFlattener` and `EntryRule`, a word lookup in `Searcher`, and `--misses` in `sources/auto.py`. Tests: `tests/test_declared.py` (18), more in `tests/test_auto.py` (43). Every rule was checked by breaking it and watching a test fail. Whole suite: 595 passed and 13 skipped with a patched Flight server, no failures.

A correction to what I said earlier: `Concept.words` was stored and merged but search never read it, so "keywords as words" alone would not have fixed the RFC miss. The Searcher now matches User words (INTERFACE, "Search by declared words"), and the description of a declared concept also carries a sample of the keywords for the vector and the Decider.

Live run on the real blueprint (scratch Flight server, local EmbeddingGemma and DecisionLite, Gemma on the Modal endpoint): 8 units applied and none rejected; 6 declared units cost 0 LLM calls and the 2 prose units cost 6 Gemma calls (the first run, before a fix below, cost 7); 9 concepts; a second run changed nothing and made 0 calls. "Câu hỏi về hồ sơ RFC thì tìm ở đâu?" and the same typed without accents return the route rule first at 0.90, which found nothing before. "rollback thay đổi" matches the clause `rollback & thay đổi`. The incident question returns its rule at 0.99, "DP" returns the glossary term at 0.99, and the owner question returns the owner unit at 0.94. An earlier attempt with Gemini on Vertex AI got a 403 from the organization's VPC Service Controls policy (it had worked before), so that run was not completed. The same declared path without any LLM (`--no-llm`) gave the same RFC result.

Found and fixed on the way: a declared description built from normalized terms lost its accents (`ho so rfc`); single-word keyword lists (`["change", "policy"]` under `tags`) scored as a vocabulary but were not treated as keywords; a name you list in `knowledge_names` lost to a generic system word such as `mode`; and the placeholder that masked an e-mail address (`[email]`) became a concept of its own, ranked in the top 3 of almost every question. Contact details are context, not noise, so masking is now off by default and kept as an opt-in. What stays forbidden is the junk concept: an extractor refuses a candidate whose name or quote is only an address, a number or a mask.

Contact details (a change after the first run): an e-mail address or phone number is context, not noise and not a concept. Inside a kept entry it stays as a context line (`notify: ops@...` is a fact of its escalation rule and goes into the concept's description). In prose, the sentence that holds it is attached as an extra evidence pointer to the larger concept it elaborates (the nearest concept in the same passage, the one before it first), with no model call; an extractor refuses a candidate that is only an address, a number or a mask. I first proposed forcing such a sentence into a concept, which was wrong and is not done. Re-run on the real blueprint with Gemma: 10 concepts, none named after the address, and the sentence became the second evidence of the scope concept (`câu hỏi thuộc nghiệp vụ của miền`). With `--evidence 3` the scope question returns it resolved to its live text.

Limit: evidence does not affect ranking. "Khi tài liệu chưa có câu trả lời thì liên hệ ai?" returned `cán bộ EXB` first, because the scope concept's title and description say nothing about contacts, so it was not retrieved for that question.

Experiment: should evidence, or a note on what context it carries, take part in ranking? One Gemma extraction was copied into variants of the host concept, and each copy was searched with the same local models (DecisionLite, EmbeddingGemma). First with 4 short questions (too vague to be fair, as pointed out), then with 6 specific contact questions written the way the source sentence reads (4 Vietnamese with domain context, 1 English, 1 about the contact person), 9 specific controls and 3 off-topic questions. Reruns gave identical numbers.

| Variant | Host MRR | Host @1 | Host @3 | Not found | Controls with the right top hit | Highest off-topic score |
|---|---|---|---|---|---|---|
| V0 baseline | 0.17 | 0 | 0 | 1 | 6 of 9 | 0.93 |
| B: generic note in the description, re-embedded ("also gives context on who to contact, with an e-mail address or phone number") | 0.51 | 2 | 4 | 1 | 6 of 9 | 0.93 |
| V3: the evidence sentence appended to the description | 1.00 | 6 | 6 | 0 | 5 of 9 | 0.94 |
| V4: note B, plus the evidence text shown to the Decider at search time | 0.75 | 4 | 5 | 1 | 5 of 9 | 0.93 |
| V5: evidence text shown to the Decider at search time only | 0.83 | 5 | 5 | 1 | 5 of 9 | 0.94 |

Reading: a short note costs no control and recovers part of the gain (it still missed the English question). Putting the evidence text in front of the Decider or the vector recovers most or all of it, but the host becomes a magnet: it took the RFC and CAB question from its rule. V3 as measured copies source text into the index, which the design forbids; V4 and V5 keep the text out but read the live source during ranking, and they still lose a control. A shorter 3-wording comparison of notes put B and C ahead of the shortest wording. Notes were English because the Decider reads English.

Found on the way and not caused by any variant: off-topic questions ("gold price today") score 0.84 to 0.93 in every variant, baseline included, so "none of these" is not working on this 10-concept index and a score cut-off would not help. Two of the nine controls (the RFC contents question and the owner question) were wrong before any change.

Shipped: note B, as `CONTACT_NOTE` in `extractors/llm_okf.py`. When the extractor attaches a contact sentence to a concept, it appends that note to the concept's description once and rebuilds the vector. Verified through the real build, not by patching copies: the same index with the note removed scored host MRR 0.17 (never in the top 3), and as built it scored 0.51 (first on 2 of 6 questions, top 3 on 4 of 6), with the controls (6 of 9) and the off-topic scores unchanged. The English question is still not found. Evidence text in ranking (V3 to V5) was not shipped: it recovers more but lets the host take answers from other questions, and V3 as measured copied source text into the index.



Not solved:

- An unrelated question ("what is the weather today?") still returns three low-confidence hits (top 0.66). That comes from DecisionLite on a very small index, not from the word lookup, which returned nothing for it. A cut-off on the Decider score, or a larger index, would show whether it matters.
- The vague topic `Mức độ bảo mật` appears in many results. It is a field name with three values as keywords, and its vector is close to everything.
- Declared concepts carry no relations. The route rule points at its document group through a keyword and a description line, not through an `APPLIES_TO` link.
- Keywords are matched as typed. A synonym the config does not list is found only by the vector.
- The answer key (a small set of labelled fields to measure recall) is not built.

## Character signals for real terms and code words (2026-11-30)

Question: a real term can look like a code word (`DP`, `rfc`, `MB01`), so can a character signal tell them apart? Today every short single ASCII value is a `token` and scores -2, so a term survives only through the field name, a cross-reference or a title. Experiment: a labeled set from this repo, 93 code words (59 backend enum values from 39 pydantic models, 16 ids and enums in the real blueprint, 18 ontology type and relation names) and 18 real terms (7 acronyms and form codes from the finance ontology, 9 keywords the user declared in route rules, 2 from the blueprint). Each signal was scored alone, as the last one added, and in a greedy build, with a lost real term costing 2 and a leaked code word costing 1 (weights 1 and 4 give the same ranking). The script is not kept in the repo; the numbers below are from one run on that set.

| Signal | Claims | Fires | Right | Return (cost saved) |
|---|---|---|---|---|
| ALL CAPS, 2 to 8 letters (`DP`) | term | 10 | 7 | +11 |
| letters and digits with no `_` or `-` (`MB01`, `qt.it.007`) | term | 5 | 3 | +4 |
| lowercase with no vowels, 3 to 6 letters (`cntt`, `rfc`) | term | 4 | 3 | +5 |
| Capitalized word (`Tags`) | term | 1 | 1 | +2 |
| underscore (`direct_rag`) | code | 35 | 35 | 0 today |
| lowercase with hyphens (`vai-tro`) | code | 5 | 5 | 0 today |
| camelCase | code | 0 | 0 | 0 |
| dot, colon or slash | code | 2 | 0 | harmful |
| letters and digits (as a code signal) | code | 8 | 3 | harmful |

Reading: all of the return is on the term side. The four term signals together take the terms lost from 18 to 4 and cost 6 leaked code words, 61% lower cost (44% at weight 1, 69% at weight 4). Each signal's gain stayed the same when it was added last. The code-side signals are exact (underscore and hyphen, 100%) but gain nothing today, because an unknown token is already dropped; they would only matter if unknown tokens were kept or sent to context. Treating "letters and digits" or "dotted" as code is wrong, because document and form codes are terms.

The set's mistakes: `AMENDS`, `USES`, `REQUIRES` (all-caps relation names), `mcp` (no vowels), `v1` and `v3` (version codes caught by the document-code rule, so exclude `^v\d+$`). The ceiling: `attt`, `cab`, `request` and `rollback` are plain lowercase words and look exactly like 87 code words (`monday`, `portal`, `api`, `refuse`); only context can tell them apart.

Limits: only 18 real terms, 9 of them from one file, so this is direction and not proof. Labels come from the source (an enum is code, a declared keyword is a term). The effect on the pipeline (which leaves are kept on the real blueprint) was not measured, because nothing was implemented.

Correction (document codes were cut): the first run of this experiment took `pl01` and `pl02` as two separate terms. They came from splitting the keywords `pl01 qt.it.007` and `pl02 qt.it.007`, which are one keyword each (form 01 or 02 of document QT.IT.007) and stay whole in the product. With them removed there are 18 real terms, the document-code signal is worth +4 and not +8 (third of four, after all-caps +11 and no-vowels +5), and the combined set lowers the cost 61% and not 65%.

Follow-up: add the full form of an abbreviation? Tested on 12 alphabetic real terms and 44 alphabetic code words, over 167 phrases from the real blueprint and the finance ontology (strict initials of 2 to 6 words, so "Data Platform" spells `DP`). The full form was in the same entry for 3 of 12 (`DP`, `attt` = an toàn thông tin, `httt` = hệ thống thông tin) and absent anywhere for 8 (`GTGT`, `HSTT`, `KTNB`, `QTTC`, `EXB`, `FAQ`, `cab`, `cntt`). Across the whole corpus the check also produced a false full form for `rfc` ("rule for calculating"), so it is only safe inside one entry or with the written pattern `Full Name (ABBR)` or `ABBR - Full Name` (3 matches here). Code words matched by luck 1 time in 44 (`mcp`). Worth building as a precise signal for abbreviations that sit next to their full form, and as a report line listing abbreviations that have none, so an author can add it. The system cannot supply a missing full form from the data, and an LLM would have to guess it.

Follow-up on the local Postgres `example_kb` (read-only session, nothing written): 1,276 leaf chunks, 60 documents, 4 domains (four scopes; no service-change scope). The hint that definitions live in the chunks is partly right. Chunks titled "Từ viết tắt" (2) and "Giải thích từ ngữ" (1) exist, only in `tes`, and are definition lists (`m) QTTC: Quản trị tài chính;`, `Trưởng Đơn vị (TĐV): Là người đứng đầu…`). The `Full Name (ABBR)` form is rare (`EXB`, 6 chunks). A matcher with two tiers mined 46 distinct pairs from all chunks: tier A, inside a definition section, takes `ABBR: Full` as it is (it must, because `EXB: Ngân hàng TMCP Ví Dụ` is a true definition whose initials do not spell `EXB`); tier B, elsewhere, needs the initials of the full form to spell the abbreviation. 20 pairs came from tier A and 26 from tier B, and all 12 tier B pairs I read were correct (`TĐV`, `CMND`, `TGĐ`, `HĐQT`, `PGĐ`). Of 15 abbreviations of interest, 4 got a definition (`QTTC`, `EXB`, `TGĐ`, `HĐQT`). `KTNB`, `GTGT` and `HSTT` have none in this database, and the IT ones (`RFC`, `ATTT`, `HTTT`, `DP`) are barely present, because the IT documents are not loaded here. Of 152 upper-case abbreviations occurring in 5 or more chunks, 34 (22%) got a definition; that figure is noisy, since it counts headings such as `QUY` and document-code prefixes. A bug to avoid when building it: re-finding the definition span in the normalized text failed for some tier B items (start -1); use the regex match offsets for the evidence pointer. At 1,276 chunks a full scan is instant; the `tsv` column exists, `pg_trgm` is not installed, and neither is needed at this size.

Context for guessing a missing full form (Gemma E4B, temperature 0, 5 abbreviations that sit in your two route rules). Same question four ways: bare ("what does RFC stand for?"), with the domain only ("a Vietnamese bank"), with the owning concept's label as a prefix on the term (`Quản lý thay đổi hệ thống thông tin › RFC`), and with the label plus its sibling keywords. Correct answers: bare 0 of 5, domain only 0 of 5, label as prefix 5 of 5, label plus siblings 5 of 5. Without context the model answered confidently and wrongly (`RFC` = Request for Comments, `CAB` = "Cơ cấu tài chính", `HTTT` = "Hệ thống thanh toán tiền tệ", `CNTT` = "Cơ chế nghiệp vụ tín dụng"), and saying "a bank" made it worse, not better. With the label it gave Request for Change, Change Advisory Board, Hệ thống thông tin, Công nghệ thông tin and An toàn thông tin. Limits: 5 abbreviations and one model; the label itself held the answer for `HTTT`, and the sibling keywords held it for `ATTT` in the last variant; only `RFC`, `CAB` and `CNTT` are clean wins with the label alone. A suggestion made this way has no evidence pointer, so it stays "suggested" until a person or a corpus match confirms it.

Which way of attaching the label? The same test was widened to 20 abbreviations (the 5 above, and 15 from the "Từ viết tắt" list of a real HR regulation in `example_kb`, definitions hidden, the document file name as the context, answers already spelled out in the title excluded) and run with different phrasings of the context. Correct of 20, with Gemma E4B at temperature 0 (reruns of the same prompt gave identical results): separator prefix `label › TERM` 13 (5 of 5 on the blueprint, 8 of 15 on the database); the same plus "do not repeat the topic" 11; "TERM is a keyword people use when they ask about label" 7, with the instruction 8; "TERM is related to label" 6, with the instruction 8; "closely connected to" 6; "synonym or shorthand" 7; "explain in context" 4; bare 2. Cause: a sentence that says the term is related to the label invites the model to answer with the label. Wrong answers that repeated 3 or more words of the label: 9 of 14 for "related to", 6 of 13 for "keyword of", 0 for the separator prefix. The instruction not to repeat helped the relation wording a little and hurt the separator a little. So the label should be given as context structure (a path), not as a relation to the term. Limits: 20 abbreviations, one model, one wording per type, and the database titles are noisier than concept labels (8 of 15 against 5 of 5), so the gap between types is a direction, not a measurement.

Does Gemma's reasoning mode help? The server (SGLang, `--reasoning-parser gemma4`) thinks only when asked: `chat_template_kwargs: {"enable_thinking": true}`, which the repo already sends for `LlmConfig(thinking="on")` on the litellm backend. No thinking budget for Gemma 4 on SGLang is documented that I could find, so a budget was emulated with `max_tokens` (512 and 2048; reasoning tokens count toward it). Same 20 abbreviations, three prompt types, 180 calls. Correct of 20, thinking off against on with 512 and on with 2048: bare 2, 1, 1; separator prefix 13, 13, 12; "keyword of" 7, 9, 8. Reasoning did not help beyond noise, cost 300 to 600 reasoning tokens per answer, and made each call 3 to 5 times slower (1.2 s against 4 to 5 s; 7.8 s for the keyword prompt at 2048). A budget of 512 cut off 5 to 12 of 20 answers before they finished; 2048 cut off none. Context mattered far more than reasoning: bare with reasoning stayed at 1 of 20, while the prefix without reasoning scored 13. A server problem: with thinking on, the answer often lands in `reasoning_content` and `content` is empty (13 of 20 at 512, 7 of 20 at 2048 for the prefix prompt), so a client that reads only `content`, as the repo's ADK client does, would see 5 of 20 correct instead of 13. Sending `skip_special_tokens: false`, which Google's docs call mandatory for the Gemma reasoning parser, changed nothing (7 empty either way). Limits: one model (E4B), 20 cases, a task that is mostly recall of context and not multi-step reasoning, and a budget that is a token cap and not a real thinking budget. Reasoning may still help harder judgments; it was not tested there. If `thinking="on"` is used against this server, the client must fall back to the end of `reasoning_content` when `content` is empty.

Grouping the unresolved abbreviations instead of asking one by one (same 20 abbreviations, Gemma E4B, thinking off, correct of 20): one by one with the label prefix 13 correct in 20 calls (26 s); grouped by owning context in groups of 3, 10 in 8 calls (14 s); groups of 5, 13 in 5 calls (9 s); the whole context group in one call, 12 in 3 calls (6 s); all 20 mixed in one call with no shared context, 12 in 1 call (4 s). Grouping costs about the same accuracy for 4 to 7 times fewer calls. Grouping by context matters for the abbreviations whose domain is not obvious: `RFC` and `CAB` stayed correct in every grouped run and were lost in the mixed run. A group of 3 was worse than 5 or the whole group, so small groups do not help. The wrong abbreviations changed from run to run, so agreement can serve as a check: across four formulations that share a context (1 by 1, groups of 3, 5 and the whole group), 12 of 20 abbreviations got the same answer every time and 10 of those were right (83%), while the 8 where the runs disagreed were right 4 times (50%); a single formulation alone is right 65% of the time. Two confident errors stayed in the unanimous set (the formulations share one model, so they share its mistakes). Limits: 20 abbreviations, one model, correlated formulations.

Fold an unresolved term into the concept it came from? Measured on the local `example_kb` (read-only), with document codes kept whole (dotted codes such as `QT.CC.020`, `QĐ.BB.011` and form codes such as `PL01B`, `MB02`, counted as codes and never cut). The first version of this count cut codes at the dots and counted the pieces as abbreviations, so `QT` (184 chunks), `DV` (229), `TC` and `NS` were fragments of codes, and the numbers below replace it. There are 88 distinct document codes (42 in 5 or more chunks) and 87 abbreviations (letters only) in 5 or more chunks; 31 have a mined definition and 56 do not. For each term, the share of its chunks that sit in its most frequent document: of the 56 unresolved abbreviations, 33 are scattered (under 50% in any one document), 19 have one clear home (50% or more in one document) and 4 have a few homes. The most frequent are scattered: `STT` 153 chunks in 38 documents, `GDV` 133 in 11, `TMCP` 101 in 29, `NHNN` 43 in 7; `KTNB` has one home (68%). The defined ones are no different (15 of 31 scattered), so scattering is a property of domain-wide terms, not of failure. Document codes behave differently: of the 42 in 5 or more chunks, 33 have one clear home (`QĐ.AA.007` 89% in one document, `PL01B` 88%, `MB16` and `QĐ.DD.010` 100%) and 9 are scattered, mostly shared procedures that many documents cite (`QT.CC.020`: 169 chunks in 11 documents). Reading: folding an unresolved term into the concept of its source is well defined for a document code and for about a third of the abbreviations, and arbitrary for the rest, whose home is the scope (a lexicon entry), not a document. A folded term should be a word plus an evidence pointer on the host (the nearest preceding concept in the passage, as for contact sentences), matched exactly and marked unconfirmed, and never written into the description, because added text in ranking made a host take answers from other questions. Limits: 60 documents; the 50% threshold is a judgment; the matcher misses definitions written in prose; the host concept inside the document was not tested because this database has no extracted concepts.

Code spelling in the matcher: the documents write form codes joined (`PL01B` in 43 chunks, `PL01 B` in none), but the keyword matcher treated `pl01 b` and `pl01b` as different, so a question typed one way missed a keyword written the other. `core/words.py` now joins a form code to a single variant letter before matching, on both sides (`pl01 b` equals `pl01b`; `pl01 qt.it.007` and `pl01 quy` are left as written). Dotted codes were already safe (`qt.it.007` matches `QT-IT-007`).

Should document codes be their own kind of lexicon entry? Tested on the local `example_kb` (read-only), with each code keyed whole. Codes in the chunks are composite: 59 of the 89 distinct codes are a form or appendix of a specific document (`MB02/QĐ.BB.011 v1.0`, `PL01B/QT.CC.020 v1.1`), and 30 are document codes. The short form name collides across documents: 15 of 29 (`MB02` is a different form in 5 documents, `MB01`, `MB03` and `MB04` in 4), so an entry keyed by `MB02` alone would merge different forms. The abbreviation machinery (a definition by `CODE: Full` or `Full (CODE)` that passes the initials check) resolved 0 of 89 codes, because the initials of a title never spell a code. Sources made for codes resolved 35 of 89 (39%), and 12 of the 30 codes in 5 or more chunks: table rows `| 1 | MB01/QĐ.BB.011 v1.0 | Đơn xin chấm dứt HĐLĐ |` (16 answers, the cleanest), `documents.policy_code` plus the file name (12; `policy_code` is filled for 24 of 90 documents, in composite form, and the title is in the file name), header lines (noisy: page footers, "PHỤ LỤC", "Bước 2" had to be filtered), `(Mã số: CODE)` and `CODE (title)` (1 each, and the second took a qualifier, "đối với KHTC", for a title). Of the 29 answers I read before adding `policy_code`, about 25 looked right. Where two sources answered (6 codes), the titles agreed on the first words for 4. The 54 codes with no answer are mostly documents that are cited but not in the database (`QC.AA.001`, 87 chunks; `QĐ.EE.012`, `QC.RR.006`, `QT.RR.007`). A third kind appears in `policy_code`: instrument numbers such as `886/2026/QĐ-TGĐ/QĐ.AA.007 v2.0` (decision number, year, issuer, document code). Every one of the 826 chunk-level `policy_code` values differs from its document's code; they probably name the appendix a chunk belongs to (not checked). Spellings vary (`QD.CC.010` and `QĐ.CC.010`), so keys must fold diacritics as the matcher does. Reading: yes, a separate kind, keyed by (form, parent document, version), resolved from structured sources, answering with a title and a kind (the prefix `QT`, `QĐ`, `QC`, `PL`, `MB` says process, regulation, policy, appendix, form) and never with an expansion. Limits: 60 documents, heuristic resolvers, and answer quality judged by reading about 30 of them.

Entity kinds from config, now in the repo. `sources/entities.py` reads an `entities:` section of `ladygraph.yaml`, next to `sources:`, and builds a lexicon from any source's Documents. Each kind has a `pattern` (named groups; `{self}` and `{other_kind}` placeholders, so a form code is built from a document code), a `key`, an `answer` (`title` or `expansion`), optional `classes` (a label from the start of a key group), `title` rules and ordered `resolvers` (`metadata`, `title`, `text`, `paren_initials`). A top-level `order` says which kind owns a piece of text, and one function (`claimed`) applies it to mentions and to every resolver. The config is validated when it loads: an unknown `{kind}`, a loop between kinds, a key group missing from the pattern, a text resolver without `title` or `{self}`, or a bad regex fails with a message that names the kind and the resolver. Run it with `python -m sources.entities --config <ladygraph.yaml> --scope <scope> --unresolved`.

On the local `example_kb` (90 documents over four scopes), with the config in `docs/entity_kinds.example.yaml`: form_code 59 distinct, 27 resolved (46%); document_code 30, 4 resolved (13%); instrument_number 70, 4 resolved (6%), a kind added by config only; abbreviation 297, 40 resolved (13%), 33 of 113 that appear in 5 or more passages. Together 31 of 89 form and document codes resolve (35%), against 35 (39%) for the earlier hand-written script, so a config carries the logic at the cost of a few codes. Pointers are an address plus a span and a fingerprint, never source text, like evidence elsewhere. Two lessons from the prototype are now in the code. The configured `order` decides ownership in every resolver, because the first run gave the document `QĐ.AA.007` the title of its form `MB02 / QĐ.AA.007`. And a title never holds a table-cell separator, because phrase-by-phrase reject lists were whack-a-mole.

What is still wrong, measured and not fixed: the abbreviation kind matches any ALL-CAPS word, so headings such as QUY, THANH and GIAO appear among the 113 frequent tokens and 80 of them have no explanation anywhere; the abbreviations that do resolve (EXB, KH, TKTT, HĐQT, NLĐ) are right. Codes whose documents are not loaded (QT.CC.020, QC.RR.006, QT.RR.007 and 3 instrument numbers) stay unresolved however the config is written. The lexicon is built and reported, but nothing in the index, the extractor or search reads it yet.

## Experiment: an absolute relevance gate (2026-11-30)

Hypothesis from a root-cause analysis of the retrieval failures: `pick` ranks options against each other, so a vague set always produces a winner and "none of these" cannot win. The proposed change is a gate on the cosine between the question and a concept's stored vector, with declared-word matches skipping it. Measured offline on one index (the real blueprint, 10 concepts, built once with the shipped extractor, EmbeddingGemma vectors, DecisionLite), without changing the Searcher.

Cosine of the question against the concept vector, first set (19 on-topic questions, 12 easy off-topic ones such as a gold price): on-topic expected concept 0.61 to 0.87 (median 0.75), off-topic best match 0.58 to 0.64. Clean gap, but the cut-off was chosen on the same questions.

Held-out set, cut-offs fixed before looking (0.64 per hit, 0.66 on the best match): 12 terse or oblique on-topic questions ("RFC là gì?", "CAB", "incident report") and 12 hard negatives (bank or IT adjacent: HR leave, a credit card, "how do I reach HR"). The expected concept stayed in the answers 9 of 12 times with or without the gate, and 7 of 12 hard negatives now returned nothing (0 of 12 before). Hard negatives reach a cosine of 0.75, so the two groups overlap between about 0.65 and 0.75 here.

Combined, 31 on-topic and 24 off-topic questions, gate on the best match: cut-off 0.64 to 0.66 keeps 27 of 27 answerable (no loss against no gate) and refuses 18 of 24 off-topic (75%, from 0%). Above 0.66 answers start to be lost (26 at 0.68, 23 at 0.72) with no extra refusals. A per-hit gate behaves the same at 0.64 and loses answers faster above it.

What it does not do: it filters, it does not re-rank. Top-1 accuracy was unchanged (10 of 19 on the first set). The 6 hard negatives still answered share vocabulary with the domain: "Phòng nhân sự liên hệ thế nào?" (cosine 0.75, matched the concept that carries the contact note, scoring 0.97 in the Decider), and three questions that begin "Quy trình ...", the name of this domain.

Caveats: small sets, one index, one embedder. A cosine scale depends on the embedder (LiteRT here, Vertex would differ) and on what the index holds, so a cut-off has to be calibrated per embedder and index, not hard-coded: take the highest best-match cosine of a few known off-topic questions, add a margin, and check it against the lowest on-topic one. Shipped afterwards, as an opt-in: `SearchConfig.min_cosine` (off by default) and `retrieval/calibrate.py` (`calibrate`, `Searcher.best_cosine`), documented in INTERFACE section 8. When the gate refuses a question it returns nothing without asking the Decider, except the concepts whose declared word is in the question. Verified through the real Searcher on all 55 questions, not offline: gate off answered 27 of 31 answerable questions and refused 0 of 24 off-topic ones (284 Decider calls, 56.6 s); at 0.64 it kept 27 of 31 and refused 18 of 24 (179 calls, 31.5 s); at 0.66 the same (174 calls, 36.0 s); at 0.70 it lost answers (24 of 31). Top-1 accuracy stayed 17 of 31. `calibrate` with the 12 easy off-topic questions suggested 0.65 (the lowest on-topic cosine is also 0.65, a gap of zero); with the 12 hard negatives it suggested 0.76 and reported that 14 on-topic questions would be refused. A tutorial script takes `--min-cosine` and `--off-topic`.

## Chunking, translation and tagger-based extraction (2026-12-06)

Ideas from the `demoGraphIndex/prep/prepare_gemma` experiment, put into the package as modules with their domain parts as config. The experiment's numbers are in its `DOCUMENT.md` (one document, reviewers were Claude agents, no gold labels). Translation, all 87 translatable chunks: Gemma E2B alone 32 ok, 34 minor, 21 major; with a term list, repair and a retry 51, 25, 11; with the NIM models 61, 22, 4. Concept extraction from text: strict precision 21.7% on a sample of 143 entities.

| Experiment idea | Where it went |
|---|---|
| Structure-aware chunker, stamp removal, table repair | `chunking/`; patterns are config (`docs/chunking.example.yaml`) |
| Translate numbered lines with offsets, then map back | `translation/aligned.py` |
| Retry flagged chunks with a stronger model | `translation/escalation.py` (a list of steps and a check) |
| Claude as the reviewer | `translation/verify.py`: any gateway model; a report, never an edit |
| Concepts by GLiNER on the translation, grounded in the original | `extractors/translate_ner.py`, kind `translate_ner` |
| Term list built by an agent with search | `authoring/` (already there); the search step in escalation is only a hook |

**Measured while integrating**
- **GLiNER load time.** 26 s was 13.6 s to import `gliner` and torch, 8.1 s to load its weights, and about 7.5 s to compile the `.tflite` for the GPU. `ner/tokenizers_encoder.py` does the tokenization with the `tokenizers` library, so now it is the compile alone: 7.6 s from a local checkpoint folder, 5.8 s from a cached Hugging Face name, with neither torch nor `gliner` imported. It matched the `gliner` package on 1,152 arrays (95 texts, 4 label sets: token ids, masks, spans, character maps). The checkpoint's `tokenizer.json` normalises with NFKC and GLiNER's own tokenizer with NFC, so the encoder sets NFC.
- **Chunker on the real document.** Reproduces the experiment's chunks: 88 of 88 identical in kind, path, phase and text. Matching them found four bugs in the port, each fixed with a test: a formula guard applied to long lines, table groups sized by the repaired text, an invisible private-use glyph lost from a regex (which then matched between every two characters, so a pattern that does not compile or matches the empty string is now refused), and a short clause with no body that was kept only in a path and so lost as content.
- **A core bug.** `only_contact_detail` returned true for any text under two words, even with no contact detail in it, so `LlmOkfExtractor` dropped every one-word concept and quote ("KPI", "limit", "70%"). It now needs a contact detail to have been removed. `extractors/reading.py` had already worked around this for its own quotation filter (see "Declared concepts and search by words" above). This changes first-version output for any document with one-word concepts.
- **Plain text for a small local model.** Asked through a JSON schema with an optional `quote` field, Gemma E2B answered `""` for every back-quote, and one numbered translation was cut before its closing brace. In plain text the same prompt gave exact words (3 of 3 probes). The local client now has `complete_text`, and the numbered translation and the back-quote use it.
- **`translate_ner` on 3 real chunks** (9 segments; Gemma E2B translates, quotes and places; GLiNER tags): the numbered translation was valid 3 of 3 with no line re-translated; 16 concepts; every evidence span matched its fingerprint and the contribution validated; 14 of 16 quotes were exact words of the original and 2 were refused as ambiguous (whole line used). 172 s and 35 model calls, nearly all of it the local model. Adding the relations step made one more call (128 s and 36 calls in that run), and E2B proposed no relations over the 16 concepts. The correctness was not judged beyond a read-through: some quotes are the right line but partly the wrong words (a concept "Board of Directors" quoted the words for the Executive Board), and the small tagger produced generic concepts ("plan", "business").

**Decisions**
- A quote is accepted as evidence only if it is in the segment and occurs once in the passage (65% of exact spans repeat within a passage on the measured document); otherwise the whole segment is the evidence.
- The tagger kinds make one relations call per document with the `llm_okf` schema and checks, using `relations_llm` or else `extractor.llm`; `relations: false` turns it off.
- A hybrid kind (model first, tagger added) was built and removed: three kinds are enough. `aligned_ner` was renamed `translate_ner`.
- Which kind runs is set by `extractor.kind` alone. A `ner:` section does not switch anything on by itself.

**The tutorial and the docs (2026-12-06, later)**
- **Moved and renumbered.** The seven `test_usage` folders became `ladygraph/tutorial/` (30 items moved and renamed, a `BRIEF.md` per lesson, an index), and the lessons were then renumbered into learning order. References in the README, `docs/` and the tests were rewritten. The two lessons that run offline give byte-identical output before and after.
- **Six lessons added:** `03_llm`, `05_chunking`, `06_ner`, `07_translation`, `09_extractor_modes` (one YAML file per mode, and `compare_extractors`) and `13_authoring` (the whole term-list builder with a scripted agent, then `approve`, then the translator's gate before and after). Each script is under 100 lines and runs on scripted stand-ins. The llm, ner and aligned-translation lessons switch to the real Gemma E2B and GLiNER with an environment variable, and that was run once with the real models.
- **`tests/test_tutorial_lessons.py`** (23 tests) runs the 14 offline scripts and checks a key output line of each, that the new lessons stay under 100 lines, that every lesson has a brief, and that every file and link a brief names exists. Breaking a lesson (padding a script, deleting a brief, a wrong answer from a stronger step, removing the confidence capping in the library) made it fail.
- **What writing the lessons found.** A clause right before a table becomes the table's title and shows only in its path; a local client is built lazily, so a missing model file shows at its first call, not at build; and the default candidate patterns of the term-list builder count "The Risk Board" and "Risk Board" as two terms, because a capital at the start of a sentence joins the next capitalized run (a limitation, now in the brief).
- **Test setup.** `pyproject.toml` pointed `testpaths` at the old lesson folders, so a bare `pytest` crashed while collecting them. It now points at `tests` (890 collected, which matches the 742 + 98 + 50 of the last full run). Three tests that read lesson files used paths from before the package moved one level down: `test_ontology_file` now passes (two failures cleared) and the real-export test in `test_auto` now runs.
- **Docs rewritten to name no deployment.** `DATA_STRUCTURE.md` (the records and the graph, with what is built and what is not in section 12) and `INTERFACE.md` (examples use a made-up documents system; the `article` type became `section`; a note says that `store`, `embedder`, `timezone` and `serve_min_trust` have no loader yet). The example YAML in `INTERFACE.md` validates the same before and after. `CONFIG.md` is new: how to write a `ladygraph.yaml`, with tested examples and `docs/example_project/`.

## Open problems

1. **Search thresholds are untuned.** The `SearchConfig` values (`per_depth`, `beam`, `hops`, `stop`, the score cut-off) are guesses. The off-topic question sometimes returns weak hits, with scores of 0.4 to 0.5.
2. **The 232 evaluation questions are not in the repo.** `update/dataset`, `litellm/dataset`, `obsCompareExp`, `dashboard_design` and `docs` were searched, and every question set found is for another domain. The tuning step stopped here, waiting for the file path. Only 4 of the 24 documents are indexed, so only the questions those 4 documents answer can be scored.
3. **Extraction is not repeatable.** Builds of the same four documents gave 62 to 73 concepts and 12 to 25 relations. The Gemma builds extracted no `rule` concepts, and the one Gemini build extracted 7. Facts can land in the wrong concept.
4. Search reads every concept on every query (about 21 ms for 70 concepts, 80% of it the vector column), so it will not scale to thousands of concepts. The hops are still computed in Python, not through the edges.
5. Context summaries and their refresh step are not implemented.
6. The extractor prompt does not require English descriptions by default. `prompt.description_language` now sets it, and the default leaves it to the model.
7. OKF export is not built.
8. `concepts_in` is not part of the official `GraphStore` interface yet.
9. **The Gemini judge is slow as a decider.** Its p50 is 13 s and its p95 is 23 s per search (see above). That is fine for building and checking, but too slow to put in front of a user unless the number of decider calls drops or the calls run in parallel.
10. **Vertex has several quirks, all measured and now handled or documented.** Each model works only in some regions (`gemini-embedding-001` in `us-central1`, `gemini-embedding-2` in `global`). `gemini-embedding-2` merges a list of strings into one vector, and `gemini-embedding-001` is not normalized. Gemini refuses a schema it finds too complex (`maxItems` of 30 or more on lists of objects), so the adapter leaves that bound out of what it sends and checks it on the answer. The service-account route has not been tried with a real key.
11. **The Flight server has limits** (see above). It has no TLS (put a proxy in front), Linux and Docker is the supported deployment, and the server and the Python package must be one engine version. The 232 questions have not been run through the Flight path.
12. Not tested on Ladybug: the vector index, bulk loading with `COPY FROM` (a naive edge backfill took 370 s for 50,000 edges), large write-ahead logs, and saving the real 55,000-character documents.
13. **The tagger kinds are not measured against `llm_okf` on real documents.** `translate_ner` ran once on 3 chunks; `ner` was never run on real text; `compare_extractors` has not been used on the 87 chunks.
14. **Never run with real models:** `escalate_llm`, `verify_llm`, a stronger model for the back-quote or for relations, and any Claude slot. They are tested with fakes.
15. **Quote accuracy.** A back-quote can name the right line and the wrong words, and nothing in the checks catches that. Whether a stronger `backquote_llm` fixes it is untested.
16. **Relations from a small model.** Gemma E2B proposed none on the one real run, and the ontology used had made-up relations, so it is not known whether the text states any.
17. The chunker is tuned on one document. Not ported: re-joining a phrase the OCR cut over several table columns.
18. The 50 older test failures above. Fixing the test paths and importing everything under one module name would clear most of them.
19. **The authoring lesson uses a scripted agent.** Running the real builder through the SDK's runner (the `claude` CLI against a gateway) was not repeated in this round, so the lesson says nothing about how good a real agent's term list is.
20. This file's opening line and several older sections still name the first deployment (EXB, finance); Only `DATA_STRUCTURE.md`, `INTERFACE.md`, `CONTEXT.md` and `CONFIG.md` (and its example project) were made domain-neutral.

## Next steps, in order

First, for the extraction modes: run `llm_okf`, `ner` and `translate_ner` on the same 87 chunks with `compare_extractors`, try a stronger `backquote_llm` and `relations_llm`, and judge a sample by hand. The numbered list below is the older search-tuning plan and still applies.

0. Decide which decider and embedder to tune with. The numbers above favour Clef or DecisionLite for speed. Tune `min_score` and `min_route` separately for each decider, because their probabilities are on different scales.
1. Get the 232 questions, or generate a set from the 4 indexed documents, and keep the ones the index can answer. The file path is still needed.
2. Score the current search as a baseline, using hit at rank 1, hit at rank 3, and the rate of empty answers on off-topic questions.
3. Vary the thresholds one at a time on a training part, and confirm on a held-out part.
4. Move entry and hops into the database using the edges, and compare against the Python version with the existing equivalence test.
5. Improve extraction (rules, repeatability), then rebuild and compare builds. Run the search benchmark again with more rounds, and once with no other job running.

## Constraints from the user

- Do not deploy the Modal apps. Calling the existing endpoints is fine.
- Run tests in an environment with all dependencies installed.
- Verify facts on the internet before asserting them.
- Give short answers when asked.

## Outside this repo

Other sessions may also edit this file, so check the date at the top.

The Flight server used for tests is our build, with the `transaction` action, at `workspace/ladybug-adbc-rs/target/release/ladybug-flight-server`. The stock 0.22.3 binary sits beside it as `.0.22.3`. The source changes are uncommitted edits in that repo (see `git diff`, plus the new `src/ladygraph.rs`). `.cargo/config.toml` there is renamed to `.off` so a Mac can build from source. To rebuild, run `LBUG_BUILD_FROM_SOURCE=1 cargo build --release --no-default-features --bin ladybug-flight-server`. That takes 20 minutes the first time and 15 seconds after a change that leaves the C++ alone.

`workspace/decision_lite` was patched (source language, optional translator, config from a string, a model pool). It has 4 old test failures because `../litert_lm` is missing. The backup made before patching lived in a session scratchpad that no longer exists.

Reading of an entry before extraction. The idea: flatten an entry, have an LLM rewrite it as one cohesive, fuller piece of prose, and extract from that. Built as `rewrite: true` on a rule or in `auto:` (`extractors/reading.py`, `ReadingExtractor`). One constraint shaped it: the index points at passages and the Resolver reads them again from the source at search time, so a passage that an LLM wrote would be unverifiable against the config. The reading is therefore a second input to the extractor, never a passage, and quotes still have to come from the real passages (a quote taken from the reading is dropped like any ungrounded quote). Text in quotation marks is routed separately and with no model: each quoted term becomes a human-stamped User word on the nearest concept, and a `mentions "a" and "b" but not "c"` rule becomes the clause `a & b & !c`, so the excluded term cannot match by itself. A quote is never rewritten: each quotation is masked as a token `[[Q1: term]]` before the model sees the entry, the model places the tokens in its prose, and the original text is put back character for character afterwards (a rewrite that leaves a token out is asked again once, then dropped).

Two measured things. First, on Gemma through the schema-constrained path a single free-text field (`text: str`) ran to the token limit on every variant tried (4096 and 1024 tokens, with and without a length cap), although the same prompt answers in 3 to 4 seconds (184 tokens) as plain JSON. A list of short paragraphs answered in 2 to 6 seconds every time, so `Reading` is `paragraphs: list[str]`. Second, the A/B on the 9 entries of `domain-config.example.json` that went to the LLM (declare off, real Gemma, with and without the reading): 5 had the same number of concepts, 2 had more with the reading (3 rules instead of 1 for the formatting block, 1 concept instead of none for a routing rule), 2 had fewer (one concept each), and the reading cost one more LLM call per entry (3 against 2 for most). Rerunning the two entries that lost concepts showed every quote grounded in the passages in the second run and 2 and 4 candidates, so the differences are within the run-to-run variation of Gemma at temperature 0, not a leak of the reading into evidence. Nine entries cannot show a gain or a loss. The quoted-word route found words on 1 of the 9 (the rendered markers of the others are lists with no quotes), because the rules that have markers are declared and skip the LLM.

So the rewrite is off by default and not recommended as a general step yet; the part with a clear return is the quoted-word route, which costs nothing. Next measurements that would decide it: entries with long fragmented fields where the extractor misses concepts today, several runs per entry, and a question set to compare retrieval. Not done: quoted words on documents that do not rewrite (a markdown policy with defined terms in quotation marks would give a lot of them).

Quotes are verbatim, and performance of the stage. First design: ask the model to copy each quoted term exactly, and check the copy. Measured on 8 synthetic entries with 3 to 7 quotations each (mixed case, accents, acronyms), real Gemma: 1 of 8 passed, the other 7 ran to the token limit, 10.2 s on average, because the model has to write double quotes inside a JSON string. Masking the quotations as tokens fixed it: 8 of 8 pass on the first try, no retries, 2.5 s on average (1.7 to 6.2 s) with 49 quotations kept verbatim. On the 9 real entries: 9 of 9 written, one call each, 2.5 s on average, 4.8 s at most, 22 s in total. The pure-code cost of finding quotations in a 200-line entry is 5 to 9 ms. The stage therefore costs one LLM call and about 2.5 s per entry that asks for it, and nothing for entries that do not; the source and the second run cost nothing.

A bug this measurement found: the quotation filter used `only_contact_detail`, which is true of any text with fewer than two words, so it silently dropped every single-word quotation ("RFC", "TKTT", "KTNB"), the main use of the quoted-word route. The earlier counts (3 quotes in the real entry, 33 in the synthetic set) were too low; with the fix they are 5 and 49. The filter now rejects only quotations that contain an e-mail address, a phone number or a mask, and a test pins single words.

Typed fields instead of free prose, and Vertex. The model no longer writes the whole reading. `Reading` is a pydantic model with short fields (`what`, `when`, `leads_to`, `related`, each a sentence of at most 320 characters) and the code stitches them, in that fixed order, into one block, so no field is a long free-text string. On Vertex (Gemini `gemini-3.5-flash`, `asia-southeast1`, thinking off, 768-token cap): the 8 quote-heavy entries all passed on the first try (49 quotations restored verbatim, 2.8 s on average, 2.5 to 3.0 s), and the 9 real entries all passed (2.9 s on average, 3.9 s at most, 27 s in total). With thinking left on, the 768-token cap cut the first probe off mid-string (`Invalid JSON: EOF while parsing a string`), because Gemini counts thinking against the output cap; `thinking="off"` fixed it, so the reading client in the tutorial now sets it. The earlier 403 from VPC Service Controls did not occur in this run. Observed, not fixed: Gemini writes longer readings than Gemma (up to 1,174 characters against 444 for the same entry) and repeats itself somewhat; and when an entry has no quotations the model sometimes writes its own `[[term]]` brackets, which stay in the text because only `[[Q<n>...]]` tokens are replaced. The Gemma run of the typed-field version was not done.

Does the reading form better concepts? Extraction A/B on Vertex (`gemini-3.5-flash`, extraction client thinking default and 4096 tokens, reading client thinking off), 68 extractions, no errors, over the 9 real LLM-bound entries of `domain-config.example.json` and the 8 quote-heavy synthetic entries. Four variants per entry: plain twice (to measure noise), plain plus the quoted-word route only, and the reading plus the quoted-word route. Noise first: two plain runs of the same entry gave identical concept titles for 7 of 9 real and 5 of 8 synthetic entries, so a difference of one concept per entry is not evidence.

Real entries, mean concepts per entry: plain 3.22 and 3.33, quoted words only 3.33, reading 3.78. The reading never gave an entry zero concepts (plain did for 1 of 9) and was never lower than plain: more 2, same 7, fewer 0. Synthetic entries: plain 2.75 and 2.75, quoted words only 3.12 (the same extraction as plain, so that gap of 0.37 is noise), reading 3.50 (more 5, same 2, fewer 1). Share of the 49 quoted terms that appear in a concept title or description: plain 59% and 65%, quoted words only 61%, reading 76%. Share that search can match once user words are counted: plain 59% and 65%, both quoted-word variants 100%.

Reading: the reading helps a little and the quoted-word route helps a lot. The quoted-word route makes every quoted term match deterministically, with no extra call, which neither plain extraction (59 to 65%) nor the reading alone reaches. The reading adds more concepts per entry (+0.45 to +0.75, against a noise of about 0.1 to 0.4) and about 11 to 17 points of quoted terms in concept text (noise 6 points), but the descriptions are no better (both say things like "used as a routing condition") and some concept types are still wrong. It costs one more LLM call and about 7 s per entry (23.5 s against 16.3 s). Limits: 17 entries, one model, and "quoted term appears in the concept text" is a proxy that a reading, which repeats every quote, is bound to score well on; no retrieval test was run, so whether the extra concepts rank better for real questions is unmeasured. The experiment script was not kept in the repo.

Lexicon entries as concepts, chained to document concepts (prototype, not in the repo). Design tried: each eligible lexicon entry becomes one concept of type `term` in a context per kind (Abbreviations, Form codes, Document codes, Decision numbers); title is the code as written (so the id never changes), description is one sentence with the meaning and the code ("Tài khoản thanh toán (TKTT), xuất hiện trong 205 đoạn." or, with no meaning found, "KTNB, chưa có tên đầy đủ trong tài liệu đã nạp, ..."), the code is a human-stamped user word, and evidence is the written meaning plus up to three mentions per document. A document concept whose evidence passage mentions a code gets a `REFERS_TO` relation to it (up to four per concept), which search follows inbound as well. The lexicon concepts ride inside each document's own contribution, because a second contribution for the same unit would replace the first. Measured on the 48 finance documents of the local `example_kb` (377 passages), with 8 of them extracted by Vertex (49 document concepts, 65 LLM calls, 341 s).

Structure: 52 of 195 entries were eligible (an entry in more than 8% of passages is a hub; an unresolved all-caps token that is also written in normal form 3 or more times is a word, not an abbreviation; the first run without the second guard made 70 concepts, 53 of them without a meaning, and the most linked-to targets were NAM, CHI and STT). Result: 50 lexicon concepts (36 abbreviations, 10 form codes, 3 decision numbers, 1 document code), 4.6 evidence each, 35 of them without a meaning found; 44 `REFERS_TO` links reaching 15 of 49 document concepts (31%) and 14 distinct codes, most linked-to NV 8, CIF 6, NH 6, UQ 6, QTTC 5 (an earlier count of 50 links and 41% also counted 6 relations that the LLM extractor itself made between document concepts). Cost: the extractor adds 412 ms per document (19.8 s over 48 documents, mostly embedding), the store doubles (831 KB to 1,737 KB, mostly embeddings), and query time did not change beyond noise (0.8 to 1.0 s). No contribution was rejected.

Retrieval is not decided: only 3 code questions and 3 meaning questions had their written meaning inside the extracted sample, which is too few to conclude. 25 control questions on the document concepts: hit@1 28% to 32% and hit@3 72% to 72% with the lexicon at hops 0, 64% at hops 1 (about two questions, within noise, but the direction is down). One mechanism is clear: a lexicon concept merges evidence from every document, and the first evidence is not the one that holds the meaning (for both form codes it pointed at another document), so the lexicon store returned the right concept but a wrong evidence (code questions evidence hit@3 0% against 100% for plain). Putting the written meaning first, which a store or searcher would have to guarantee across units, raised it to 67% for code and 100% for meaning questions at hit@3. Before building: a guaranteed primary evidence, a larger question set (needs more documents extracted), and a decision on the 35 concepts with no meaning, whose only use is the links.

How good are the links? The rule "the document concept's evidence passage mentions the code" is coarse. Of the 44 `REFERS_TO` links, 6 cannot be checked because the code's mention in that passage is not kept as evidence (the cap of 3 per document). Of the other 38, the code is inside the concept's own evidence span for 4, within 60 characters for 10, within 150 for 14, within 400 for 25, and 13 are farther (up to 610 characters). The median distance is 186 characters while the median evidence span is 22. Tight links read right ("Giám đốc Khối QTTC" to QTTC, "Chi phí XLN khởi kiện" to XLN, "Tổng Giám đốc/Người được UQ" to UQ). Loose ones are only neighbours in a long passage: "Ngân hàng TMCP Ví Dụ" (a name in the header of a decision) is linked to QĐ, CTHĐQT and QTTC because they appear in the same header, and "Tổng Giám đốc" is linked to KHCN, KHDN and NV because they sit in one table row. `Relation.weight` exists, so the next try is to weight a link by its distance (or keep only the tight ones) and not to treat every shared passage as equal.

Pruning with a heuristic (less is more). I labelled the 42 checkable `REFERS_TO` links by hand (one labeller): 4 strong (the code is in the concept's own title), 18 plausible (a field of a form, or an item listed in a form's guidance) and 20 coincidental (neighbours in a table row or a header). Single signals: code in the concept's own words keeps 4 (all strong, no coincidental, 18% of the good links); distance up to 60 characters keeps 12 with 4 coincidental; the concept's evidence in the first 120 characters of its passage (it is the heading, such as a form title) keeps 16 plausible with 0 coincidental. The rule used: keep a link when the code is in the concept's own words, or when the concept's evidence starts within the first 120 characters of the passage and the passage mentions at most 4 codes. On the labels it keeps 20 of 42 with 100% precision and 91% of the good links (it loses the two form-code links of "Chi phí XLN"). Then a lexicon concept with no meaning and no surviving link in that document is dropped. Caution: the 120 was chosen after seeing that form titles start at 86 to 114 characters, on the same 42 labels, so it is a hypothesis to check on more documents, not a result.

Prototype with the rule: lexicon concepts 50 to 23 (those with no meaning 35 to 8), `REFERS_TO` links 44 to 22, document concepts with a link 15 to 9, evidence per lexicon concept 4.6 to 3.0, store 1,737 KB to 1,237 KB (base 831 KB). Retrieval, with the same small question set: the 25 control questions are unchanged at hops 0 (hit@1 32%, hit@3 72%) and hit@3 at hops 1 goes from 64% to 68%; code questions with the written meaning first reach evidence hit@1 67% (0% before pruning); n is 3, so this shows no loss and nothing more. Query time did not change beyond noise. No scoring model was needed: three structural signals separate the labelled links. A model (a Decider or an LLM judge) would be worth trying only if the heuristic fails on more documents.

Added to the code. `extractors/lexicon.py` (`LexiconExtractor`) and a `concepts:` section of the `entities:` config (`ConceptRules`, a per-kind `label` and `concept` flag), with the pruning rules from the measurement above as defaults; the ontology marks the relation `origin: entities` and the LLM extractor no longer offers such a relation to the model. On the local example_kb with the cached Vertex extractions it gives what the prototype gave: 23 lexicon concepts (8 without a meaning), 22 `REFERS_TO` links from 9 of 49 document concepts, no contribution rejected. Writing the tests found three faults that the prototype had hidden. The check for "this mention is the written meaning" compared start positions, but the answer's span is the whole definition line and the mention is the code 3 characters into it, so the meaning was never put first; it now tests that the mention lies inside the span (the prototype's "meaning first" run reordered by passage and was not affected). A context was made even when every concept for it was dropped; it is now made only when a concept ends up in it. And the abbreviation pattern of the example config, `(?![\w.])`, did not match a code followed by a full stop, so a code at the end of a sentence was never found; it is now `(?![\w]|\.[\w])`. The measurements above used the old pattern, so their mention counts are slight underestimates; the totals on the same data barely moved (196 entries against 195). Still open: a guaranteed primary evidence across units (a store or searcher matter), and some meanings keep fragments of the code in their text (`MB04.QĐ.AA. Bảng theo dõi ...`) because the title cleaning does not remove every spelling of a code.

