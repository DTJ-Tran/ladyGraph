<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/ladygraph-lockup-reverse.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/ladygraph-lockup.svg">
    <img alt="ladyGraph" src="docs/images/ladygraph-lockup.svg" width="360">
  </picture>
</p>

# LadyGraph

LadyGraph is a knowledge-graph index over business internal documents. Those documents can include skills, policies and guidelines, or business-application configurations. It accepts documents from other systems: a vector database (where the documents have already been chunked), an ACID database such as SQL or Postgres, a document-oriented database, or simply JSON files. It uses an LLM to find the concepts in them, and records those concepts, how they relate, and exactly where each one is grounded. A question is answered by walking that index, and the answer carries a pointer to the original text.

**Documentation:** <[https://daves-tran.mintlify.app/](https://ladygraph.io.vn/)>

### Where documents come from

| The system holding your documents | How LadyGraph reads it |
|---|---|
| An ACID database: SQL, Postgres | `kind: sql` (`SqlSource`). You write the queries that list the documents and read their chunks. Tested on SQLite. The Postgres queries have not been run against a production database. |
| JSON or YAML files, such as rules, glossaries and settings | `kind: json` (`JsonSource`). Rules pick the entries, or `auto: {}` finds the knowledge from the shape of the data. |
| An application's configuration as Python objects | `kind: pydantic` (`PydanticSource`). |
| Markdown files, such as skills, policies and guidelines | `kind: markdown` (`MarkdownSource`). Headings split a file into documents. |
| A vector database that holds chunked documents | No built-in adapter. Implement the `Source` interface (`manifest` and `read`) and return each document with its chunks as passages. |
| A document-oriented database | No built-in adapter. Implement the `Source` interface, or export the documents as JSON files for `JsonSource`. |

See [Config and markdown sources](#config-and-markdown-sources) for the config of each kind.

The ideas that shape the code:

- **The index points, it never copies.** A piece of evidence is an address, a span (start and length) and a fingerprint of the exact words. The text stays in the source system and is read back when a hit is shown. If the words change, the fingerprint no longer matches and the hit is dropped.
- **Concepts are equal, contexts nest.** A concept sits in one context, and contexts form a tree of topics. Typed relations (`APPLIES_TO`, `APPROVED_BY`, ...) link concepts across contexts.
- **Vectors choose where to start, small models decide.** The embedder picks starting contexts. Every choice between topics, and between concepts, is made by a small decision model that reads the question together with the options, with "none of these" as an option.
- **A document is saved all or nothing.** The concepts and the document's version record go into the index in one transaction, even when the index is on another machine.
- **Only documents in force are indexed.** Access labels travel with the data and are never enforced by LadyGraph.

Terms are defined in [`CONTEXT.md`](CONTEXT.md). The design is in [`docs/INTERFACE.md`](docs/INTERFACE.md) and [`docs/DATA_STRUCTURE.md`](docs/DATA_STRUCTURE.md). The maintainers' log of what is built, measurements and open problems is [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Where this folder sits

LadyGraph is developed as one folder next to the things it depends on. Every path in this README is relative to this folder, so `../decision_lite` is the sibling folder that holds the DecisionLite SDK.

```
workspace/
├── ladyGraph/            this package
├── decision_lite/        the DecisionLite SDK (installs as `decision-sdk`)
├── ladybug-adbc-rs/      the Ladybug Flight server in Rust, with our patch (src/ladygraph.rs)
└── embedding_model/      embeddinggemma-2-text-270m.litertlm (160 MB), the local embedding model
```

A host project can load LadyGraph by path instead of installing it: put this folder on `sys.path`, then import its top-level packages (`core`, `stores`, `retrieval`, ...). See [Using it from a host project](#using-it-from-a-host-project).

## Getting started

You need Python 3.12 (see the note on Python versions below). Work from this folder.

Pick one way to set up the packages. Both read the same list, [`docs/requirements.txt`](docs/requirements.txt).

```bash
# A. conda (recommended for the tutorials): environment file docs/environment.yml, creates an env named "ladygraph"
conda env create -f docs/environment.yml
conda activate ladygraph

# B. venv + pip
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r docs/requirements.txt

pip install -e ../decision_lite      # DecisionLite; optional (tutorial 11)

python -m pytest tests -q
```

[`docs/environment.yml`](docs/environment.yml) sets Python 3.12 and then installs `docs/requirements.txt` with pip, so the two files never drift apart. Update an existing env with `conda env update -f docs/environment.yml --prune`. Optional packages (the GLiNER tagger, `modal_deploy`, the ADBC driver) are commented out in `requirements.txt`; uncomment what you need. `litellm[proxy]` is there because tutorial 07 runs a LiteLLM gateway.

The test suite runs without any service. A test that needs something you do not have (a model file, the Flight server binary, a live endpoint) skips itself.

`requirements.txt` gives lower bounds only, not a lock file. The code was developed against the versions in [Dependencies](#dependencies).

If you installed `decision-sdk` before the folders moved, that install still points at the old location. Run `pip install -e ../decision_lite` again.

What you can run depends on what you have:

| You have | You can run |
|---|---|
| nothing but the packages | the tests, `tutorial/01_core`, `tutorial/10_stores` (against a server you start) |
| the EmbeddingGemma model file (`../embedding_model/`) | `tutorial/02_embedding`, and DecisionLite once `decision-sdk` is installed |
| a Postgres database with the expected tables, plus an LLM | the whole build and search in `tutorial/12_retrieval` |

## Using it from a host project

A host project that already depends on some of the same libraries needs only the rest. The table lists the versions LadyGraph was developed and tested with. The list is not pinned: compare it with your own lock file.

| Package | LadyGraph tested with | Note |
|---|---|---|
| `pydantic` | 2.13.5 | older 2.x was not tried |
| `PyYAML` | 6.0.3 | - |
| `SQLAlchemy` | 2.0.52 | - |
| `httpx` | 0.28.1 | - |
| `google-adk` | 2.9.2 | older 2.x was not tried |
| `google-genai` | 3.6.1 | **not tried on 2.x** |
| `google-auth` | 2.58.0 | - |
| `cryptography` | 50.0.1 | - |
| `litellm` | 1.99.0 | only for the Gemma endpoint (`--llm gemma`) |
| `litert-lm-api` | 0.20.0 | for the local embedder and DecisionLite |
| `ladybug` | 0.23.1 | for the stores |
| `pyarrow` | 25.0.1 | for the Flight client |
| `decision-sdk` | 0.1.0 | install from `../decision_lite`; it needs `mediapipe` (1.2.3) and `numpy` (2.3.5) |

Things to know before wiring it in:

- **Import by path.** From the host project's folder this works: `sys.path.insert(0, "<path>/ladyGraph")`, then `from core.model import Concept`, `from stores.memory import InMemoryStore`, `from retrieval import Searcher`. The eight top-level names LadyGraph uses (`core`, `llm`, `embedding`, `decision`, `retrieval`, `sources`, `stores`, `extractors`) are generic, so put the path first and check for clashes in your environment.
- **Postgres URL.** `postgresql://` makes SQLAlchemy load `psycopg2`. With `psycopg` 3 installed, set `PG_DB_URL` to `postgresql+psycopg://user:password@host:5432/dbname`. Both dialects were checked to load, without connecting.
- **Python version.** LadyGraph was developed on 3.12 and `decision-sdk` requires 3.12 or newer. LadyGraph on 3.11 has not been tried.
- **Docker.** An image that copies the whole folder also carries `embedding_model/` (160 MB) and any built `ladybug-adbc-rs/target/`. Exclude them in `.dockerignore` if the image should not.

## Architecture

The diagrams are [C4](https://c4model.com) component diagrams written in PlantUML, using the C4 library that ships with PlantUML (`!include <C4/C4_Component>`). In every diagram an arrow means "uses at run time". Separately, every package imports its types from `core`, and `core` imports no other package.

The diagrams are rendered to `docs/images/`. Their PlantUML sources are `docs/diagram1.puml` to `docs/diagram4.puml`. To re-render them, use the PlantUML extension in VS Code, or run the `plantuml` command (needs Java and Graphviz):

```bash
plantuml -tpng -o images docs/diagram*.puml
```

### 1. Components, one per package

![Components, one per package](docs/images/ladygraph-components.png)

| Package | What it does | Imports from | Third-party |
|---|---|---|---|
| `core` | The data model (Concept, Evidence, Relation, Context, Contribution), the interfaces other packages implement, the ownership and merge rules, validation, validity periods, the update loop `run_update`. Imports nothing else of ours. | none | pydantic, PyYAML |
| `sources` | Turns systems into Documents. `SqlSource` reads a database. `JsonSource`, `PydanticSource` and `MarkdownSource` read config and notes: each flattens and normalizes its input into Records (`flatten.py`), and one `FlatSource` turns Records into Documents (see [Config and markdown sources](#config-and-markdown-sources)). Also a factory from a config file, and `SourceResolver`, which reads the live text of a piece of evidence. | `core` | SQLAlchemy, PyYAML, pydantic |
| `extractors` | `LlmOkfExtractor`: prompts the model with one changed Document and returns one Contribution. The wording of its prompts is config (`prompt.py`, see [Domain wording and the term list](#domain-wording-and-the-term-list)). (`declared.py` and `okf_bundle.py` are empty placeholders.) | `core`, `llm` | pydantic |
| `authoring` | Tools that write config files for a deployment. Today: the term-list builder, an agent (Claude Code on a model endpoint you run) that proposes a glossary. Nothing at index or search time imports it. | `core`, `extractors`, `sources`, `llm` | none: it drives the `claude` CLI |
| `llm` | `LlmClient`: a structured JSON answer from Gemini (ADK), a LiteLLM endpoint (Gemma) or a LiteRT-LM model on this machine (`litert.py`), with retries and schema repair. Vietnamese to English translation. Google sign-in shared with the embedder. | none | google-adk, google-genai, pydantic, PyYAML; litert-lm-api for the local client |
| `ner` | `SpanTagger`: find labelled spans in text without generating, for concept extractors that do not call an LLM per document. Helpers for labels, long text and candidates, a fake, and `LiteRtGliner` (GLiNER as a LiteRT model on this machine). See [Local models](#local-models-the-litert-llm-client-and-the-span-tagger). | none | numpy, tokenizers; ai-edge-litert, only when a model is built (the `gliner` package only as a fallback) |
| `chunking` | Cuts a long, loosely structured text into passages with a heading path (`chunking:` on a markdown source). Rank patterns, stamps and repairs are config. |
| `translation` | Aligned translation with offsets, escalation across models with a check, verification by a second model, term hints. No model SDK; a model is a function or an `LlmClient`. |
| `embedding` | `Embedder`: `LiteRtEmbedder` (EmbeddingGemma on this machine) and `VertexEmbedder` (Google models). Vectors are unit length. | `core`, `llm` | litert-lm-api, google-genai, pydantic |
| `decision` | `Decider`: `pick` one option or none, `score` texts. DecisionLite, Clef (`/v1/systemone`), an LLM judge, a lexical decider, a composite, and fakes for tests. | `core`, `embedding`, `llm` | httpx, decision-sdk, PyYAML, pydantic |
| `retrieval` | `Searcher`: entry by vector, routing down the context tree, judging concepts, relation hops, resolving evidence. | `core`, `decision`, `embedding` | none |
| `stores` | `GraphStore` implementations: `InMemoryStore`, `LadybugStore` (embedded, one writer), `LadybugFlightStore` (a Ladybug server over Arrow Flight), and `open_index`. | `core` | ladybug, pyarrow |
| `modal_deploy` | Modal apps that serve Gemma and Clef. Nothing else imports them. Use them as a starting point for your own deployment. | none | modal, requests |

### 2. Indexing path

![Indexing path](docs/images/ladygraph-indexing.png)

`run_update` is the whole update loop. For each changed Document it extracts, validates and saves. A document whose result fails validation is rejected as a whole, and nothing of it is stored.

### 3. Search path

![Search path](docs/images/ladygraph-search.png)

Search never calls the model that built the index. Vectors only choose where to start at each depth of the tree. When no option fits a context, "none of these" wins, so a context without an answer scores low. That last step only ranks options against each other, so on a small or vague index something always wins, and an off-topic question still gets an answer. An optional relevance gate fixes that: with `SearchConfig(min_cosine=...)`, a question whose closest concept has a lower cosine gets no answer and costs no Decider call. A concept whose human-declared word is in the question still comes back. The gate is off by default, because a cosine depends on the embedder and on the index, so measure the cut-off with `retrieval.calibrate(searcher, scope, off_topic=[...], on_topic=[...])`, which returns a suggestion and says when the two groups overlap. On the sample blueprint, a cut-off of 0.64 to 0.66 refused 18 of 24 off-topic questions, kept all 27 answerable ones, and cut the Decider calls by 38% (about 40% less search time). Questions that share the domain's own words, such as an HR question in an IT index, still get through.

### 4. Stores and the Flight server

![Stores and the Flight server](docs/images/ladygraph-stores.png)

An index is one `.lbdb` file. One process can own it for writing, or many can read it. `LadybugFlightStore` lets other machines read and save through a server that owns the file.

The embedded store and the Flight store run the same plan, so they cannot disagree about what a save does. The store contract tests (`tests/test_store_contract.py`) run every scenario on the in-memory store, the embedded store and the Flight store.

### Dependency rules in the code

- `core` imports no other package. It defines the interfaces (`Source`, `Extractor`, `GraphStore`, `Embedder`, `Resolver` in `core/pipeline.py`), and the other packages implement them.
- `llm/base.py` defines `LlmClient`, `decision/base.py` defines `Decider`, and `retrieval/searcher.py` defines `ConceptSource`. Each interface is a `Protocol`, so a test can pass a fake.
- Every external service sits behind one adapter: the database in `sources/sql.py`, models in `llm/`, `embedding/` and `decision/`, the index in `stores/`.
- `ner` imports no other package of ours. Its interface and helpers import no model SDK; `ner/litert_gliner.py` imports numpy, and imports `ai_edge_litert` and `tokenizers` only when a real model is built. It does not import torch or `gliner` unless you ask for that fallback. `llm/litert.py` imports `litert_lm` only when it first needs the engine.
- `authoring` is a leaf: nothing imports it, and it imports no model or gateway library. It reaches a model only through the `claude` CLI and a URL you configure (the endpoint is yours to run, outside ladyGraph: [`docs/gateway_contract.md`](docs/gateway_contract.md)).
- Each package that talks to a model or a database ships a fake (`llm/fake.py`, `embedding/fake.py`, `decision/fake.py`, `stores/memory.py`), which is how the suite runs offline.

## Config and markdown sources

Business configuration has no fixed shape: routing rules, escalation rules, a glossary, skill routing, and notes written as markdown. Three sources read it without a database. Each one first flattens and normalizes its input into Records, because the extractor needs the same thing from all of it: a title, metadata, and passages of plain text it can quote.

```
JSON or YAML file  --JsonSource-------+
pydantic model     --PydanticSource---+-->  Record  -->  FlatSource  -->  Document  -->  extractor
markdown files     --MarkdownSource---+
```

| Source | Input | Shape | One Document per |
|---|---|---|---|
| `kind: json` | a `.json`, `.yaml` or `.yml` file, `path` may contain `{scope}` | map | entry that a rule selects |
| `kind: pydantic` | `provider: package.module:function`, which returns a model for the scope | map | entry that a rule selects |
| `kind: markdown` | a folder, a file or a glob | decompose | section (heading) |

For JSON and pydantic, `rules` pick the entries with a JSON Pointer and say how to read them. This is a routing rule from a blueprint, and what the extractor receives:

```yaml
rules:
  - pointer: /query_route_rules/*       # one Document per rule
    kind: routing rule
    id: id
    title: label
    render: { markers: dnf }            # "a & b & !c" is written as a sentence
    labels: { markers: A question is routed here when it }
    metadata: { topics: topic_ids }
```

```
query_route_rules~entertainment   title: Entertainment expenses
  [markers]  A question is routed here when it: mentions "tiếp khách" and "chi phí" but not "hội nghị"; or mentions "quà tặng"
  [route]    route: direct_rag
  [topic_ids] topic_ids: expenses; approval
```

Normalizing removes what is not knowledge: empty values are dropped, text is NFC, booleans become "yes" and "no", nested keys become `a.b: value`, and `where: {enabled: true}` leaves out switched-off rules. A new kind of input needs only a `Flattener`, a function from the raw input to Records. The full reference is in [`docs/INTERFACE.md`](docs/INTERFACE.md) under "Flat sources". Run `PYTHONPATH=. python tutorial/04_sources/hello_flat_sources.py` to see all of it on sample data. The same `ladygraph.yaml` works with `python -m sources.plan --config <file> --scope <scope>`.

A real blueprint is mostly plumbing (thresholds, switches, budgets, refresh intervals) with a little knowledge in a few recognizable shapes: keyword lists, label-plus-vocabulary entries such as routing rules, glossary terms and taxonomies, a short description of the domain, and references that tie one entry to another. Writing a rule per kind of entry does not scale to files nobody controls, so `auto: {}` on a json or pydantic source finds the knowledge from the shape of the data and says why:

```yaml
- name: domain
  kind: json
  scheme: cfg
  path: config/{scope}.json
  auto: {}                                    # no rules. Optional: passage, protected, redact, knowledge_names, system_names
  triage: { cache: triage.json }              # optional: a Decider judges long text; its answers are saved
```

```bash
PYTHONPATH=. python -m sources.auto --file <config.json> [--all]    # what is kept, what is dropped, and why. No model
```

What it does, in order: every object in a list is an entry (a rule, a term, a field, a block) and the rest of the file is one profile entry. Each leaf is scored from the kind of value (a number, a switch or a code word like `direct_rag` explains nothing; a phrase, a sentence or a list of phrases does) and from its field name (`label`, `markers`, `aliases` lean to knowledge; `enabled`, `max_rows` to configuration). A leaf that points at another entry, by its id or by a term that entry defines, scores more, because it explains why the neighbours are related. Entries marked `kind: secret` or `visibility: restricted` are skipped. A long text built from smaller texts (a system prompt assembled from its blocks) is dropped as a copy. An entry left with only its label is dropped. `a & b & !c` markers are written as words, and an id that refers to an entry is written as its title. An e-mail address or phone number inside a kept entry stays as a context line, because it says who to contact. On a real 106-leaf export this kept 21 leaves in 8 documents. A Decider, when given, reads only long text (12 words or more) and asks whether it describes the domain or only tells an assistant how to behave. Its answers are saved by fingerprint, so the file holds no wording.

An entry that a person already described does not need a model to read it. A routing rule, a glossary term or a taxonomy has a name and the words people use for it, and an LLM only turns those into fragments, such as a concept made of one keyword out of sixteen. With `auto`, an entry that has a title and keyword lists but no prose to read is declared, and the `DeclaredExtractor` makes exactly one concept from it, with no LLM call. The title is the concept, the keywords and aliases are its User words (stamped as human-declared), and its description repeats a sample of the keywords, so the vector and the Decider read them too. Search matches a question against those words: a concept whose keyword is in the question is returned with a fixed score (0.9) whatever the Decider said, and the hit's path shows the word that matched (`word:hồ sơ rfc`). Matching ignores case and accents, takes whole words, and understands `a & b & !c` clauses as the backend does. Entries with prose still go to the LLM, so one source can hold both: `DeclaredOrLlm(DeclaredExtractor(...), LlmOkfExtractor(...))`. On the sample blueprint, 6 of 8 entries cost no LLM calls. The question "where do RFC requests go" now finds its rule first, which it did not before, even typed without accents. Set the ontology type of declared concepts with `auto: {types: {"query route rules": routing}}`.

After a run, `python -m sources.auto --file <config> --misses` lists the fields that were dropped although their value reads as language, so a real fact lost to a score is visible. It exits with status 1 when there are any. A name you list in `knowledge_names` always counts as knowledge, even if it is also a generic system word such as `mode`. A contact detail is context for a concept, not a concept: an extractor refuses a candidate whose name or quote is only an e-mail address, a phone number or a mask. The sentence that holds one becomes extra evidence of the larger concept it elaborates, the nearest concept in the same passage with the one before it preferred, with no model call. A hit shows it when more than one evidence pointer is asked for (`SearchConfig.max_evidence`, or `--evidence` in the tutorial script). Search ranks a concept by its title and description, not by its evidence, so the extractor also adds one short fixed note to that concept's description ("Also gives context on who to contact, with an e-mail address or phone number.") and rebuilds its vector. The note holds no source text. On the sample blueprint it moved the host concept from never in the top 3 of six specific contact questions to the top 3 on four of them, with no other question changing. A deployment that must not send contact details to a model can mask them with `auto: {redact: [email, phone]}`; masking is off by default.

Listing `exclude:` fields by hand does not scale to a config nobody controls, so a decision model can judge them. Add `triage: {cache: triage.json}` to a json or pydantic source and run the command below once. A Decider (DecisionLite, Clef or an LLM judge) answers one question per kind of field, such as "Field `notify` of an escalation rule: it holds an e-mail address. Knowledge or a setting?". Fields the rule does not mention are judged, and fields it names (`fields`, `render`, `labels`, `metadata`, the title) are always kept.

```bash
PYTHONPATH=. python -m sources.triage --config tutorial/04_sources/flat/ladygraph.yaml --scope finance --decider lite
```

The answers go into `triage.json`, one per kind of field and not per value, so the model runs a few dozen times, once. Every later run reads that file and calls no model. The saved file is also what keeps the index correct: flattened text is fingerprinted and read again at search time, so a model that answered differently on a later run would make valid evidence look stale. Review the file and change `keep` to override a decision, or delete an entry to decide it again. A field is dropped only when the model is confident it is a setting (`drop_threshold`, default 0.7). An unsure answer or a model error keeps the field. On the sample config, DecisionLite dropped the e-mail to notify and the on/off switch, and kept `action`, though only just (p=0.69 against the 0.7 threshold). Check the margins.

A markdown file keeps its words as written. Front matter gives the title, validity, access labels and metadata, headings split the file, and a code fence or table stays in one block.

In a host application, `provider: host_app.services.settings:load_settings` reads the live settings of a domain, so the same rules index what the backend uses for routing. The `sources/` folder holds modules named `json.py` and `pydantic.py`. Always run code as `python -m sources.<module>` or by importing `sources.<module>`, never from inside the `sources/` folder, which would hide the standard `json` module.

## Domain wording and the term list

What differs between deployments is wording and vocabulary, not logic, so it is config. Three things carry it, all in `ladygraph.yaml` or in files it names. The code stays the same.

### The extraction prompt (`prompt:`)

The prompts used to say "You index Vietnamese bank policy text". They are now a fixed prompt plus a `prompt:` section. With no section, the default names no domain and no language ("You index documents."). [`docs/prompt.example.yaml`](docs/prompt.example.yaml) is the finance deployment's version, which reproduces the earlier wording.

```yaml
prompt:
  domain: Vietnamese bank policy text          # "You index <domain>."
  word_language: Vietnamese with diacritics
  skip: ['article numbers ("Điều 5")']
  example:                                     # optional few-shot; a type is an ontology type, or @first / @last
    passage: "Điều 9. Mức chi hội thảo tối đa 2 triệu đồng/người, do Phòng Hành chính duyệt."
    candidates:
      - {word: mức chi hội thảo, type: "@first", description: Maximum spend per person at a seminar., quote: Mức chi hội thảo tối đa 2 triệu đồng/người}
  pick: {domain: Vietnamese bank policies, label_language: Vietnamese, label_example: Chi phí tiếp khách}
```

| Key | What it sets | Default |
|---|---|---|
| `domain` | what the documents are | `documents` |
| `concept_hint` | what counts as a concept | something a reader could search for, of one of the concept types |
| `word_language` | how a concept's word is written | the document's own language and spelling, keeping diacritics |
| `description_language` | the language of descriptions | left to the model |
| `skip` | one "Skip ..." line each | article or section numbers and headings; anything only mentioned |
| `extra` | free text added after the rules | none |
| `example` | a few-shot example: `passage`, `candidates` (word, type, description, quote), optional `relations` | a short English example |
| `pick` | the topic-placement prompt: `domain`, `label_language`, `label_example` | follows `domain` |
| `contact_note` | the fixed note added to a concept whose evidence is a contact sentence | the earlier English wording |

- A typo in a key is an error, not a setting that is silently ignored.
- An example that names a type the ontology does not have is left out with a warning, so the model is never shown a type it may not use.
- The text is inserted into the prompt, never run through `str.format`, so braces in your wording are safe.
- Concepts are stamped `llm-okf/<model>/p2`, plus `-<8 hex digits>` when the config differs from the default, so a concept says which wording produced it.
- In code: `load_prompt(path)` reads the section, and `LlmOkfExtractor(llm, prompt=...)` takes it. Without the argument the default is used.

### The term list (`glossary.yaml`): proposed and approved

The translator's glossary (`llm/glossary.yaml`) lists Vietnamese terms and the English the model must use. An entry now carries optional metadata:

| Field | Meaning |
|---|---|
| `vi`, `en` | the term and its rendering |
| `expect` | lower-case stems that must appear in the English. Optional: it defaults to the `en` text. |
| `ok_if`, `contamination` | as before |
| `status` | `approved` (the default) or `proposed` |
| `kind`, `confidence`, `source` | `public` or `internal`; `high`, `medium` or `low`; where the English came from. Informational. |

The gate enforces only `approved` entries. A `proposed` entry is shown to the model as a hint and never rejects a translation, so a term nobody has read yet cannot break good output. Files without `status` behave as before.

### Building the term list (`ladygraph.authoring`)

The builder writes a proposed glossary. It is an authoring tool: it runs when you build the list, never at index or search time.

```
texts of a Source (or files)
   -> candidate terms (patterns you set)
   -> agent: Claude Code (--bare), tools Read + Edit + search_term only, engine = a model on your endpoint
   -> lexicon_out.yaml --repair--> proposals --confidence cap--> glossary.proposed.yaml   (every entry: status proposed)
   -> a person approves entries                                                          -> glossary.yaml
```

```bash
python -m ladygraph.authoring doctor  --config ladygraph.yaml      # the claude CLI, the endpoint, the key, the engine
python -m ladygraph.authoring build   --config ladygraph.yaml --source policies --dry-run
python -m ladygraph.authoring build   --config ladygraph.yaml --source policies --out glossary.proposed.yaml
python -m ladygraph.authoring approve --in glossary.proposed.yaml --confidence high      # or --terms THKH KHDN
```

`build` takes the texts from a source of the config (`--source NAME`, `--scope`) or from files (`--texts FILE...`, blank lines separate passages). `--glossary` skips terms an existing glossary already has. [`docs/glossary_builder.example.yaml`](docs/glossary_builder.example.yaml) is the full example. The section is `glossary_builder:`:

| Key | What it sets |
|---|---|
| `engine` | the model name your endpoint serves (required) |
| `gateway` | `base_url`, and `api_key_env`: the NAME of an environment variable (leave it out if the endpoint does not check keys) |
| `source_language`, `target_language` | for the agent's instructions |
| `search` | `provider: none` or `tavily`, `api_key_env`, `max_words` and `max_chars` of a query |
| `candidates` | `patterns` (regexes for terms worth deciding), `ignore`, `min_count`, `max_terms` |
| `limits` | `max_turns`, `timeout_s`, `max_document_chars` |
| `output` | where the proposed glossary goes |

The prompt's `domain:` is reused to tell the agent what the documents are.

What the code enforces, instead of asking the model to behave:

- **Search sends the term only.** The guarded search tool (`authoring/search_guard.py`, a small stdlib MCP server) refuses a query longer than `max_words` or one line, and logs every query to `search_queries.jsonl` in the work folder. A refused query is neither sent nor logged.
- **`high` confidence is earned.** It stays only when a logged search names the term, or the documents spell it out ("... (THKH)", the words before it start with its letters). Otherwise it becomes `medium`. An entry with no English is `low`.
- **The agent is sealed.** `--bare` skips user settings and hooks, `--tools Read,Edit` leaves no shell and no web, and the one extra tool is the search guard. Keys travel in the environment, never on the command line or in a file.
- **Agent mistakes are repaired or reported.** Values with an unquoted colon are quoted before parsing, terms that were not asked about are dropped, and the report says how many of each. A run that exits with an error, or writes no entries, raises an error with the agent's message. It never reports "0 proposed".
- **Nothing is enforced until a person approves it.** `approve` promotes entries by term or by minimum confidence.

Files in the work folder: `candidates.txt`, `document_chunks.txt`, `lexicon_out.yaml` (what the agent wrote), `search_queries.jsonl`, `mcp.json` (the search tool, with the key by reference; written when search is on), `harness.jsonl` (every turn and tool call) and `harness.err`.

**What it needs, outside ladyGraph:** the `claude` CLI on PATH, a model endpoint you run that speaks the Anthropic Messages API (LiteLLM is one way), and optionally a search key. [`docs/gateway_contract.md`](docs/gateway_contract.md) says exactly what the endpoint must provide. ladyGraph ships no gateway and adds no Python package for this.

**One measured run** (a 251-passage Vietnamese policy document, a large reasoning model as the engine): 28 candidates, 26 proposed and 2 unresolved, 7 searches, 13 `high` claims lowered to `medium`, 229 s and 19 turns. Some proposals were wrong: "KH" came out as "plan" and "HĐTG" as "credit contract", both at `medium`. That is why entries start as `proposed`.

**Limits.** Claude Code is the only runner. The default candidate patterns catch acronyms and runs of capitalized words, so domain phrases and acronyms with a lowercase suffix ("LCs") need your own patterns. The builder reads the passages of a source as they are, without cleaning. `doctor` sends no model request, so an endpoint without the Messages API passes `doctor` and fails at build time (with the error shown).

## One file to point at: `ladygraph.yaml`

`ladygraph.yaml` is the only file a program is given. It holds the settings, and it names the two data files that sit beside it:

```yaml
ontology: ontology.yaml      # the types and relations
glossary: glossary.yaml      # the term list for translation (written by the builder, reviewed by people, so it stays its own file)
```

- **Relative paths are relative to this file's folder**, not to where the program was started. That holds for `ontology:`, `glossary:`, the `sources:` entries, and the model and checkpoint paths of `extractor:`. A tokenizer is a Hugging Face name unless the path exists, and a hosted model's name is never treated as a path.
- **A key that names a missing file is an error** that says which key and where it looked. Both keys are optional.
- **Who wins:** paths and objects passed in code, then the `LADYGRAPH_EXTRACTOR` variable (for `extractor.kind` only), then the file, then the defaults.
- **Read it:** `project_paths(path)` gives the resolved paths, `load_ontology(path)` and `load_glossary(path)` give the objects (the ontology in the core format; the demo's mined ontology still goes through its own converter), `load_extractor_config`, `load_prompt` and `load_sources` read their sections. Each section is read separately from the same file.
- **Not covered yet:** `glossary_builder.output` is not resolved by this rule.
- **A tutorial for writing your own, with the other YAML files:** `docs/CONFIG.md`.

## Choosing the extractor: the `extractor:` flag

Which extractor finds the concepts is a setting, not code. With no `extractor:` section, the first version (`llm_okf`) is built, as before.

```yaml
extractor:
  kind: ner             # llm_okf (default) | ner | translate_ner
  llm: {backend: litert, model: model/gemma-4-E2B-it-gpu.litertlm, device: gpu}
  ner:
    tagger: {tflite: model/tflite/gliner_gpu.tflite, tokenizer: model/gliner_small-v2.5, device: gpu}
    labels: {organization: unit, "performance indicator": rule}    # tagger label -> ontology type
```

| kind | who finds the concepts | model calls | relations |
|---|---|---|---|
| `llm_okf` | a model reads the document and lists them | one per document, plus one per concept to place it | yes |
| `ner` | the span tagger (GLiNER); descriptions are a template | one per concept, to place it, and one per document for relations | yes, from the model (below) |
| `translate_ner` | the tagger on a translation, grounded in the original (see below) | as `ner`, plus translation and back-quotes | as `ner` |

- **Relations in `ner` and `translate_ner`.** A tagger names no relation, so one model call per document asks for them, with the `llm_okf` schema and checks (the quote must be in the text, the types and cardinality must fit; what fails is dropped). The model is `extractor.relations_llm` if set, else `extractor.llm`. `relations: false` turns it off. It is skipped when fewer than two concepts were found or the ontology has no relation a machine may create. Measured once with E2B on 3 real chunks: the call ran and E2B proposed none, so a stronger `relations_llm` is the first thing to try.
- **Switch one run without editing the file:** `LADYGRAPH_EXTRACTOR=ner`. A wrong value is an error, not a silent default. The variable cannot add settings the file lacks: `ner` without an `extractor.ner:` section fails with a message.
- **Build it:** `build_extractor("ladygraph.yaml", embedder=...)` reads this section and the `prompt:` section. `llm=`, `tagger=` and `embedder=` passed in win over the file. A local model builds lazily, so nothing loads until the first call.
- **What stays the same in every kind:** a concept's evidence is a quote found in the passage as written, placement and relation checks are shared code, and the result goes through the same validation. Only the step that finds concepts differs.
- **A one-word or bare-figure concept is kept** ("KPI", "70%"). Until this was fixed, every kind dropped any one-word concept or quote, because the contact-detail check counted words and not contact details. Only an e-mail address or a phone number, with at most a stray word, is dropped.
- **Compare before switching:** `compare_extractors(doc, ontology, registry, a, b)` runs two extractors on one document and returns what only `a` made, what only `b` made, what both made, and an agreement score. It writes nothing.
- **Not measured yet:** how `ner` and `translate_ner` compare with `llm_okf` on real documents. The tests use fakes. `docs/extractor.example.yaml` is a full example.

## Long text, translation and verification

Four modules, each usable alone and each placed where it belongs in the pipeline. They came from an experiment on one document, and every
language- or document-specific rule is configuration, not code.

| module | what it does | where it plugs in |
|---|---|---|
| `chunking/` | cuts a long, loosely structured text (OCR, converted PDF) into passages that know their heading path; drops stamps, keeps short clauses, repairs table fragments, flags chunks for review | a markdown source: `chunking:` on the source entry (`sources/markdown.py`) |
| `translation/aligned.py` | cuts a passage into segments with offsets, translates them as numbered lines in one call, refills what is missing | anywhere: it takes a function `ask(prompt) -> text` |
| `translation/escalation.py` | a cheap step first, a check, stronger steps only for what fails; a later answer replaces the current one only if it has no more problems | anywhere; a `before` hook per step can add a term search |
| `translation/verify.py` | a second model reports errors in (source, translation) pairs; a verdict that does not echo its source is not trusted | an escalation check (`verifier_check`), or called directly |
| `extractors/translate_ner.py` | tags the translation, maps each find back to a verbatim quote of the original | `extractor.kind: translate_ner` |

```yaml
sources:
  - name: policy
    kind: markdown
    scheme: pol
    path: docs/*.md
    chunking: {ranks: ['Section\s+\d+\.', '\d+\.\s', '[a-z]\)'], body_starts_at_rank: 0, end_pattern: 'Distribution:'}   # see docs/chunking.example.yaml

extractor:
  kind: translate_ner
  llm: {backend: litert, model: models/gemma-4-E2B-it-gpu.litertlm, device: gpu}      # places concepts; also translates unless `translate_llm` is set
  ner: {tagger: {tflite: models/gliner_gpu.tflite, tokenizer: models/gliner_small-v2.5}, labels: {organization: unit}}
  translate:
    translation: {source_language: Vietnamese, target_language: English, domain: policy text}
    escalate_llm: {backend: litellm, model: big-model, api_base: "http://localhost:4000/v1"}     # only for a line whose translation fails the check
    verify_llm: {backend: litellm, model: checker, api_base: "http://localhost:4000/v1"}         # a checker behind your gateway (for example a hosted model)
```

```python
from ladygraph.translation import AlignedTranslator, Step, escalate, make_check, term_hint

check = make_check()                                   # empty answer, or numbers that differ; add `glossary=` or `extra=[...]`
steps = [Step("local", lambda src, hint: small(src + hint)), Step("big", lambda src, hint: large(src + hint))]
outcome = escalate(source_line, steps, check)          # outcome.text, outcome.route ("first" | "escalated" | "first_kept"), outcome.attempts
```

- **The evidence rule does not change.** The concept's word is in the tagger's language, but its evidence is a quote found in the original by `locate_quote`.
  The back-quote is accepted only if it is in the segment and occurs once in the passage (65% of exact spans repeat within a passage on the measured document, and
  a repeated quote could point at the wrong copy); otherwise the whole segment is the evidence.
- **Measured once, on 3 real chunks, with the real local models** (Gemma E2B translates, quotes and places; GLiNER tags; 9 segments): the numbered translation was
  valid on all 3 first tries with no line re-translated; 16 concepts; every evidence span matched its fingerprint and the contribution validated; 14 of 16 quotes were
  exact words of the original and 2 were refused as ambiguous (whole segment used); 172 s and 35 model calls in all, almost all of it the local model, not the tagger.
  Not judged for correctness beyond a read-through: some quotes were the right segment but partly the wrong words (a concept "Board of Directors" quoted the words
  for the Executive Board), and the small tagger produced generic concepts ("plan", "business"). Treat it as a working path with measured plumbing, not as measured quality.
- **Plain text for the local model.** The numbered translation and the back-quote use `complete_text` (no JSON wrapper). Wrapped in a schema, E2B answered `""` for
  every back-quote and one numbered answer was cut before its closing brace. A client without `complete_text` is asked through a one-field schema.
- **Ways it still fails:** the quote may be the wrong words in the right segment; a translation can pass the number check and still be wrong; a small model may
  not follow the numbered format (the missing lines are translated one by one, and that is counted in `extractor.stats`).
- **A checker is a report.** A verdict never edits a translation and never marks a concept verified. "Claude as the verifier" means a Claude model served by the
  gateway you run (LiteLLM stays outside ladyGraph); ladyGraph does not call it directly and does not run Claude Code for this.
- **Search before a bigger model:** give the step a `before` hook that returns a term-search result. The search itself (Tavily or another) stays outside the
  runtime, as the term-list builder does.
- **Chunker:** tuned on one document. `docs/chunking.example.yaml` is that document's configuration; on it the chunker reproduces the experiment's output exactly
  (88 of 88 chunks) when `CHUNK_PARITY_DIR` points at the experiment. Not ported: re-joining a phrase that the OCR cut over several table columns. A pattern that cannot
  compile or matches the empty string is refused when the config loads.

## Local models: the LiteRT LLM client and the span tagger

Two interfaces for work that should run on this machine. Both follow the embedder's pattern: a small engine protocol so tests need no model file, a lazy import of the heavy library, one lock because the engines are not thread-safe, and a fake for tests.

### A local LLM client (`llm/litert.py`)

`LiteRtLlmClient` is an `LlmClient` over a LiteRT-LM model (Gemma 4 E2B as a `.litertlm` file). It takes the same `complete` and `acomplete` calls as the ADK client, so the `Translator`, and anything else that depends on `LlmClient`, runs on it unchanged.

```python
from ladygraph.llm import LiteRtLlmClient, LlmConfig, Translator
from ladygraph.llm.adk import create_client

llm = LiteRtLlmClient("model/gemma-4-E2B-it-gpu.litertlm", device="gpu")      # or: create_client(LlmConfig(backend="litert", model=..., device="gpu"))
print(Translator(llm).translate("Chi vượt 10% định mức cần Tổng Giám đốc phê duyệt.").text)
```

- **Structured output is constrained decoding.** The pydantic schema goes to the engine, which can only emit JSON that matches it. Without that, the model answered in a fence with its own key names ("translation" for "english"), which no repair step fixes. The extraction schema (nested models, `$ref`, enums, `maxItems`, `maxLength`) was accepted as it is. If an engine refuses a schema, the client falls back for that schema to an instruction plus the same validate-and-repair step the other backends use, and logs it once. Either way the answer is validated against the pydantic class.
- **Reproducible.** Greedy sampling (top_k 1, temperature 0, fixed seed) gave the same answer on repeated calls.
- **Stateless and serialized.** Each call is a fresh conversation, so a prompt carries its own context. One lock serializes calls.
- **Config:** `LlmConfig(backend="litert", model=<path to the .litertlm>, device="cpu"|"gpu"|"npu", max_output_tokens, thinking, repair_attempts)`.

Measured on a Mac, Gemma 4 E2B on the GPU: loading plus the first call took about 12 s, then three Vietnamese-to-English sentences took 5.7, 7.7 and 11 s through the `Translator` with the packaged glossary, all passing the gate on the first attempt. Extracting concepts from one short passage took 12 to 16 s. It is a local and private path, not a fast one.

Limits: only this one model on the GPU was tried (`npu` and the `thinking` setting are untested). Token counts are not reported in `LlmUsage`. The packaged translator prompt carries the whole glossary, which is part of why a sentence takes seconds.

### A span tagger (`ner/`)

An `LlmOkfExtractor` asks a model for concepts and quotes. A tagger finds spans of text and labels them, with a score, in one small model run. `SpanTagger` is the interface for building extractors on that:

```python
tagger.recognize(texts, labels, threshold=0.5, flat=True)   # -> one list of Span(start, end, text, label, score) per text, or None for a text it cannot take
```

| Piece | What it does |
|---|---|
| `SpanTagger`, `Span` | the Protocol and the result. Offsets are into the text as passed: pass `faithful(passage.text)` to get positions in the coordinates evidence uses. |
| `recognize_all` | a tagger carries `labels_per_call` labels at most; this splits any number of labels into calls and merges the spans |
| `recognize_windowed` | text longer than the tagger can take: overlapping word windows, a window that does not fit is halved, spans come back in the full text's offsets |
| `merge_spans` | spans without clashes from several lists: best score wins, the same rules as the model's decoder |
| `spans_to_candidates` | spans to candidate dicts (word, type, description, quote) through a label to type map: the join to the grounding an extractor does with `locate_quote` |
| `FakeSpanTagger` | for tests |
| `ner.litert_gliner.LiteRtGliner` | GLiNER (zero-shot: any labels you name) as a LiteRT `.tflite`, on the CPU or GPU |
| `ner.tokenizers_encoder.TokenizersEncoder` | GLiNER's tokenization and collation without PyTorch (the `tokenizers` library, a regex and numpy). `LiteRtGliner` uses it by default. |

```python
from ladygraph.core.normalize import faithful
from ladygraph.ner import recognize_windowed, spans_to_candidates
from ladygraph.ner.litert_gliner import LiteRtGliner

tagger = LiteRtGliner("model/tflite/gliner_gpu.tflite", tokenizer="gliner-community/gliner_small-v2.5", device="gpu")
text = faithful(passage.text)
spans = recognize_windowed(tagger, text, ["organization", "date", "percentage"], size=8)
candidates = spans_to_candidates(spans, {"organization": "Body", "percentage": "Rule"}, min_score=0.5)
# ground each candidate's quote in the passage with locate_quote, then assemble and validate the Contribution, as LlmOkfExtractor does
```

There is no tagger-based extractor in the package yet. This is the interface one is built on; the experiment in `demoGraphIndex` is such an extractor.

What the converted model is, and was measured to do (`gliner_small-v2.5`, GPU):

- **Fixed shapes.** The `.tflite` takes a batch of 2 texts, 28 subwords, 15 words and 5 label slots. A 13-word sentence with numbers already did not fit, so real text needs `recognize_windowed`. The adapter returns `None` for a text that does not fit and answers an empty text with `[]`.
- **Fast.** Six short texts against seven labels (two calls) took 134 ms; the two long sentences took 24 and 41 ms windowed. The PyTorch model took about 1.7 s per chunk in the experiment.
- **Matches the reference.** On six sentences its entities were identical to `GLiNER.inference`, and offsets were exact.
- **Float32 on the GPU.** The DeBERTa encoder overflows in float16, so the adapter forces float32.
- **Loads in about 8 s, with no PyTorch.** The `gliner` package would import torch (about 14 s) and load weights the `.tflite` makes unnecessary (about 8 s), for a total near 26 s. `TokenizersEncoder` does the same preparation with the `tokenizers` library: a local checkpoint folder loaded in 7.6 s and a Hugging Face name from the offline cache in 5.8 s, with neither torch nor `gliner` imported. What remains is compiling the `.tflite` for the GPU (about 8 s), which is not cached between processes. `encoder_kind="gliner"` forces the package, and `"auto"` falls back to it if the checkpoint lacks `tokenizer.json` or `gliner_config.json`.
- **Exactly the same inputs as GLiNER.** On 95 texts and 4 label sets (Vietnamese, CJK and Arabic, tabs, double spaces, symbols outside the vocabulary, real lines of a policy document) all 1,152 arrays matched: token ids, attention and word masks, spans, and the character maps. One thing differs between files: the checkpoint's `tokenizer.json` normalizes with NFKC (turning `…` into `...`) while GLiNER's own tokenizer uses NFC, so the encoder sets GLiNER's normalizer. Only the whitespace splitter and the span model are supported; anything else raises, and `auto` falls back.
- **Zero-shot with generic labels is the same weak signal as before.** Percentages were reliable ("200%" at 0.94); "Ceiling" came out as a rating level (0.43) and "KHUT" as money (0.57). The labels you choose matter more than the runtime.
- **English only.** `gliner_small-v2.5` is an English checkpoint. Vietnamese text needs a multilingual checkpoint or translation first.

A latent bug in the experiment code is fixed here: GLiNER's `prepare_batch` silently drops empty texts, so an empty string in a batch shifted every later result onto the wrong text. The adapter answers empty texts itself and checks the map GLiNER returns.

Converting a checkpoint to `.tflite` is outside this package (the scripts are in `demoGraphIndex/prep/prepare_gliner/convert`).

The tests that need the real files skip themselves unless you name them: `LITERT_LLM_MODEL` (and `LITERT_LLM_DEVICE`) for `tests/test_litert_llm.py`, and `GLINER_TFLITE`, `GLINER_TOKENIZER` (a name or a local folder) and `GLINER_DEVICE` for `tests/test_ner.py`.

## Folder structure

```
ladyGraph/
├── README.md                    this file
├── CONTEXT.md                   the vocabulary (Source, Document, Concept, Evidence, Context, ...)
├── core/                        data model, interfaces, merge rules, validation, update loop
│   ├── model.py                 Concept, Evidence, Relation, Context, Contribution, DocVersion
│   ├── pipeline.py              Source, Extractor, GraphStore, Embedder, Resolver, run_update
│   ├── merge.py                 apply_contribution: who owns what when a Document changes
│   ├── concept.py               the JSON shape the model must answer in
│   └── validate.py, validity.py, ontology.py, registry.py, normalize.py, address.py, query.py, runner.py
├── sources/                     Documents from SQL, JSON, pydantic models and markdown; the Resolver
│   ├── sql.py, factory.py, plan.py, resolver.py
│   ├── flatten.py               Record, Flattener, normalizing, EntryRule, FlatSource (Records to Documents)
│   ├── signals.py, auto.py      find the knowledge in any config by its shape, with reasons (python -m sources.auto --file <config>)
│   ├── triage.py                a Decider judges which fields are knowledge; saves its answers (python -m sources.triage)
│   ├── entities.py              entity kinds from the `entities:` config: codes and abbreviations with their meaning (python -m sources.entities)
│   ├── combined.py              CombinedSource: several sources in one scope without dropping each other's documents
│   └── json.py, pydantic.py, markdown.py
├── extractors/                  one Document in, one Contribution out
│   ├── llm_okf.py               (declared.py and okf_bundle.py are empty placeholders)
│   ├── prompt.py                the wording of the prompts as the `prompt:` config (load_prompt)
│   ├── lexicon.py               codes and abbreviations as concepts, linked to the document concepts (`entities:` config)
│   ├── reading.py               a cohesive reading of each config entry before extraction; quoted terms as user words
│   └── docs/                    design notes (FR.md, LOGIC.md)
├── authoring/                   tools that write config for a deployment; not imported at runtime
│   ├── config.py, candidates.py glossary_builder: config; candidate terms from passages
│   ├── runner.py, search_guard.py  Claude Code as the agent (--bare, Read + Edit); the term-only search tool
│   ├── proposals.py, build.py   repair the agent's YAML, cap confidence, write a proposed glossary
│   └── cli.py                   python -m ladygraph.authoring doctor | build | approve
├── chunking/                    cutting long text into passages with a heading path; config, structure, tables, quality checks
├── translation/                 aligned translation, escalation, verification, term hints
├── ner/                         span tagging: SpanTagger, label and window helpers, candidates, fake, LiteRtGliner (litert_gliner.py)
├── llm/                         LlmClient (Gemini, LiteLLM, LiteRT-LM: litert.py), Google sign-in, translation, glossary.yaml (terms: approved or proposed)
├── embedding/                   Embedder: LiteRT and Vertex AI
├── decision/                    Decider: DecisionLite, Clef, LLM judge, lexical, composite
├── retrieval/                   Searcher
├── stores/                      GraphStore: memory, embedded Ladybug, Flight client, open_index
├── tutorial/                    lessons for new developers, one folder per module, each with a BRIEF.md (see tutorial/README.md)
├── modal_deploy/                Modal apps for Gemma and Clef
├── tests/                       pytest suite (41 test files); flight_server.py starts a real server for tests
└── docs/                        INTERFACE.md, DATA_STRUCTURE.md, invariant.md, PROBLEM_SPACE.md, PROGRESS.md, papers,
                                 prompt.example.yaml, glossary_builder.example.yaml, gateway_contract.md
```

## Tutorial code (`tutorial/`)

A learning space for a new developer: `ladygraph/tutorial/` has one folder per lesson, each with small runnable scripts and a `BRIEF.md` that says what it teaches, what it needs and what every file does. [`tutorial/README.md`](ladygraph/tutorial/README.md) lists the lessons in order.

| lesson | you learn | runs with nothing but Python? |
|---|---|---|
| `01_core` | addresses, text normalization, fingerprints, concept and evidence | yes |
| `02_embedding` | turning text into vectors and ranking passages | needs the embedding file |
| `03_llm` | one interface for any model, and config-driven model choice | yes (a stand-in) |
| `04_sources` | reading a database, config or markdown into Documents | `hello_flat_sources.py`: yes |
| `05_chunking` | cutting long, messy text into passages with a heading path | yes |
| `06_ner` | finding labelled terms with a tagger (GLiNER) | yes (a stand-in) |
| `07_translation` | translating with positions, escalation, checking, and a local-model vs Claude experiment | yes (stand-ins; real models are optional, see its `BRIEF.md` Dependencies) |
| `08_extractors` | calling a model, then Document to concepts with evidence | needs a model endpoint and a database |
| `09_extractor_modes` | `llm_okf`, `ner` and `translate_ner` side by side, and `compare_extractors` | yes |
| `10_stores` | writing the index to a Flight server safely | needs the server binary |
| `11_decision` | choosing between options with a decider | `hello_decisionLite.py`: needs the embedding file |
| `12_retrieval` | the whole system: build an index, search it, time it | needs a database, a model and the embedding file |
| `13_authoring` | the term-list builder: candidates, a safe agent answer, a search that cannot leak, approval | yes (a scripted agent) |

Run a lesson from the `ladygraph/` folder, with the package installed: `PYTHONPATH=. python tutorial/01_core/hello_core.py`. The lessons are scripts, not tests: `pytest` runs only `tests/`. The build and search scripts take options: `--llm gemma|vertex`, `--embedder litert|vertex`, `--decider clef|lite|lexical|vertex`, and `--server grpc://host:port --token <token>` to use an index on a Flight server; see `tutorial/12_retrieval/BRIEF.md`.

### Pointing the tutorials at your own services and files

Endpoints, the database and the Google Cloud project are never written in the code. The scripts read them from environment variables, and `.env.example` lists them with placeholder values. Copy it, fill it in, and load it into your shell (for example `set -a; source .env; set +a`). A script that needs a variable that is not set stops before any network or database call, prints one line that names the variable, and exits with code 2. A test that needs one is skipped. Only the code path that uses a variable requires it, so `--llm vertex` needs `VERTEX_PROJECT` and `--llm gemma` needs `GEMMA_URL`. The other settings are constants near the top of each script, so a reader sets them once. The default paths for the model file and the Flight server binary are now relative to `utils/` (the folder that holds `ladyGraph`), so they work wherever the project sits. The environment variables `EMBEDDING_MODEL_PATH` and `LADYBUG_FLIGHT_SERVER` override them.

| Setting | Where | What to put |
|---|---|---|
| `PG_DB_URL` | environment variable | a Postgres URL, for example `postgresql+psycopg://user:password@host:5432/dbname`. Inside `the host project` use the `postgresql+psycopg://` form. There is no default, so always set it. |
| `EMBEDDING_MODEL` | `tutorial/12_retrieval/01_build_index.py`, `02_search.py`, `03_bench_search.py`, `tests/test_real_finance.py` | the model file. The default is `<utils>/embedding_model/embeddinggemma-2-text-270m.litertlm`. Set `EMBEDDING_MODEL_PATH` to use another file. A script that needs the file and cannot find it prints where it looked and exits with code 2. |
| `MODEL_FILE`, `MODEL` | `tutorial/02_embedding/hello_embedder.py`, `tutorial/11_decision/hello_decisionLite.py` | the same file, with the same default and the same `EMBEDDING_MODEL_PATH` override. |
| `MODEL` | `tests/test_litert_embedder.py`, `tests/test_decision_lite_adapter.py` | the same file, with the same default and override. The tests skip when the file is not there. |
| `TITLES`, `SCOPE` | `tutorial/12_retrieval/01_build_index.py` | which documents to index: the scope (`finance`) and the start of each document title. Change both for your data. |
| `GEMMA_URL` | environment variable | the base URL of an OpenAI-compatible endpoint serving Gemma E4B, without a trailing `/v1`, for example `https://<your-gemma-endpoint>`. `modal_deploy/deploy_gemma.py` is one way to run it. Needed by `--llm gemma` and the Gemma demos. |
| `CLEF_URL` | environment variable | the base URL of an endpoint that implements `POST /v1/systemone`, for example `https://<your-clef-endpoint>` (`modal_deploy/deploy_clef_sglang.py`). Needed by `--decider clef` and the Clef demos. |
| `VERTEX_PROJECT` | environment variable | your Google Cloud project id, for example `<your-gcp-project>`. `GOOGLE_CLOUD_PROJECT` is the fallback. Needed by the Vertex options. |
| `VERTEX_LLM`, `VERTEX_EMBEDDER` | `tutorial/12_retrieval/01_build_index.py`, `02_search.py`, `03_bench_search.py` | a (model, region) pair for the LLM and for the embedder. These are not personal, so they stay constants. |

## Dependencies

### Python packages the code imports

The version column is what the code was developed and tested with. The list is not pinned; [`docs/requirements.txt`](docs/requirements.txt) and [`docs/environment.yml`](docs/environment.yml) install it with lower bounds. For a host project's own lock file, see [Using it from a host project](#using-it-from-a-host-project).

| Package | Version | Used by | Why |
|---|---|---|---|
| `pydantic` | 2.13.5 | `core`, `sources`, `llm`, `embedding`, `decision`, `extractors` | the data model and every config |
| `PyYAML` | 6.0.3 | `core`, `sources`, `llm`, `decision` | ontology, source and glossary files |
| `SQLAlchemy` | 2.0.52 | `sources` | reads documents from the database |
| `psycopg2-binary` | 2.9.13 | `sources` | the Postgres driver that a `postgresql://` URL selects. With `psycopg` 3 use `postgresql+psycopg://` instead. |
| `httpx` | 0.28.1 | `decision` | calls the Clef endpoint |
| `google-adk` | 2.9.2 | `llm` | the model layer for Gemini and LiteLLM |
| `google-genai` | 3.6.1 | `llm`, `embedding` | Vertex AI and Gemini API clients. `google-adk` 2.9.2 declares `google-genai` below 3, so a fresh install resolves to 2.x, which has not been tried. |
| `google-auth` | 2.58.0 | `llm`, `embedding` | service-account sign-in (installed with `google-adk`) |
| `litellm` | 1.99.0 | `llm` | the `litellm` backend, used for Gemma. `google-adk` does not install it. |
| `litert-lm-api` | 0.20.0 | `embedding`, `llm` (local client), `decision-sdk` | provides the `litert_lm` module: the local EmbeddingGemma engine and the local LLM |
| `ai-edge-litert-nightly` | 2.5.0.dev20261201 | `ner` | runs the GLiNER `.tflite` (`CompiledModel`). Imported only when a model is built. |
| `tokenizers` | 0.22.2 | `ner` | the subword tokenizer for GLiNER, with no torch. Imported only when a model is built. |
| `huggingface_hub` | 1.33.0 | `ner` | only to find a checkpoint by Hugging Face name (a local folder needs nothing). Imported only then. |
| `gliner` | 0.2.27 | `ner` (fallback and tests) | GLiNER's own tokenizer and collator: the fallback if `TokenizersEncoder` cannot be built, and the reference the tests compare against. Imports torch. |
| `numpy` | 2.4.6 | `ner` | the span decoder |
| `ladybug` | 0.23.1 | `stores` | the embedded LadybugDB engine |
| `pyarrow` | 25.0.1 | `stores` | the Arrow Flight client |

### Local packages and tools

| What | Where | Notes |
|---|---|---|
| `decision-sdk` (0.1.0) | `../decision_lite`, install with `pip install -e ../decision_lite` | DecisionLite, the local decision model. Without it `DecisionLiteDecider` cannot be used and its tests skip. The other deciders work. It needs Python 3.12 or newer, `litert-lm-api`, `mediapipe` (1.2.3), `numpy` (2.3.5) and PyYAML. |
| `ladybug-flight-server` | `../ladybug-adbc-rs` | the Flight server, with our patch. See [The Flight server](#the-flight-server). |

### Optional and test packages

| Package | Version | Used for |
|---|---|---|
| `pytest` | 9.1.1 | the test suite |
| `cryptography` | 50.0.1 | tests build a throwaway service-account key |
| `requests` | 2.34.2 | the demo scripts in `tutorial/12_retrieval`, and `modal_deploy` |
| `modal` | 1.5.5 | `modal_deploy` only |
| `adbc-driver-flightsql` | 1.13.0 | the ADBC way of calling the Flight server (the package does not import it) |

### External systems and files

| What | Needed for | Notes |
|---|---|---|
| A Postgres database | every build, and every search that resolves text | It needs five tables, `documents`, `document_versions`, `document_amendments`, `upload_jobs` and `rag_chunks`. Their columns and the queries that read them are in `tutorial/08_extractors/sql_source.yaml`, which is also the template for describing your own database. |
| One LLM | building an index | Gemma E4B on an OpenAI-compatible endpoint, or Gemini on Vertex AI (`--llm`). |
| A Clef endpoint | the `clef` decider | optional. Use `--decider lite`, `lexical` or `vertex` without it. |
| A Google Cloud project with Vertex AI | the `vertex` options | Sign in once with `gcloud auth application-default login`, or use a service account (`llm/base.py` documents the fields). Each model works only in some regions. |
| The EmbeddingGemma model file | local embedding, DecisionLite | The default is `<utils>/embedding_model/embeddinggemma-2-text-270m.litertlm` (160 MB), and `EMBEDDING_MODEL_PATH` overrides it. It comes from [litert-community/embeddinggemma-2-text-270m-litert-lm](https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm) (Apache-2.0, not gated), if you need to fetch it again. |
| Java and Graphviz | rendering the diagrams | optional |
| The `claude` CLI | `ladygraph.authoring` | the agent that builds the term list. Not a Python package. |
| A model endpoint for the agent | `ladygraph.authoring` | one you run yourself, Anthropic Messages API with tool use (LiteLLM is one way). See [`docs/gateway_contract.md`](docs/gateway_contract.md). |
| A web search key | `ladygraph.authoring` with `search.provider: tavily` | optional. Only the term is sent. |
| A LiteRT-LM model file | `LiteRtLlmClient` | a `.litertlm` LLM such as Gemma 4 E2B (2.3 GB for the GPU build). |
| A GLiNER `.tflite` and its tokenizer checkpoint | `LiteRtGliner` | the converted model (about 685 MB) and a local folder or Hugging Face name of the same checkpoint. Only `tokenizer.json` and `gliner_config.json` from it are used. |

### Environment variables

| Variable | Meaning |
|---|---|
| `PG_DB_URL` | the Postgres URL used by the source configs (`env:PG_DB_URL`), for example `postgresql+psycopg://user:password@host:5432/dbname`. No default. |
| `GEMMA_URL` | the base URL of the Gemma endpoint, without `/v1`. Required by `--llm gemma` and the Gemma demos. |
| `CLEF_URL` | the base URL of the Clef endpoint. Required by `--decider clef`, the Clef demos and the live Clef test. |
| `VERTEX_PROJECT` | your Google Cloud project id (`GOOGLE_CLOUD_PROJECT` is the fallback). Required by the Vertex options. |
| `EMBEDDING_MODEL_PATH` | path to the EmbeddingGemma `.litertlm` file. The default is `<utils>/embedding_model/embeddinggemma-2-text-270m.litertlm`. |
| `LADYBUG_FLIGHT_SERVER` | path to the `ladybug-flight-server` binary, for the Flight tests and `tutorial/10_stores/run_db.sh`. The default is `<utils>/ladybug-adbc-rs/target/release/ladybug-flight-server`. |
| `LADYGRAPH_READ_TOKEN`, `LADYGRAPH_WRITE_TOKEN` | the login for a Flight server, used by the build, search and benchmark scripts |
| `LADYGRAPH_LIVE` | set to `1` to run the live test on real documents (`tests/test_real_finance.py`) |
| the variable named in `glossary_builder.gateway.api_key_env` | the key the term-list builder sends to your model endpoint. Optional: leave the setting out if the endpoint does not check keys. |
| `LITERT_LLM_MODEL`, `LITERT_LLM_DEVICE` | a `.litertlm` LLM file and its backend (`cpu` by default, `gpu` or `npu`), for the real-model test of `LiteRtLlmClient` and the real-model option of `tutorial/03_llm` and `tutorial/07_translation`. The backend must match how the file was built: a `-gpu` file on `cpu` fails with `tf_lite_prefill_decode not found in the model`. |
| `CLAUDE_GATEWAY_URL`, `CLAUDE_MODEL` | `tutorial/07_translation/hello_compare.py` only: the address of a LiteLLM gateway you run (for example `http://localhost:4000/v1`) and the model alias it serves (`claude-cli` in `tutorial/07_translation/liteLLMExample/`). ladyGraph reaches Claude only through such a gateway. Unset, that side uses a stand-in. |
| `LITELLM_MASTER_KEY` | the gateway key. `liteLLMExample/run_litellm.sh` starts the proxy with it (default `sk-anything`) and `hello_compare.py` sends the same value. |
| `GLINER_TFLITE`, `GLINER_TOKENIZER`, `GLINER_DEVICE` | tests only: the GLiNER `.tflite`, its tokenizer checkpoint (name or folder) and `cpu` or `gpu`, for the real-model test of `LiteRtGliner` |
| `TAVILY_SEARCH_API` | the default name of the search key variable (`glossary_builder.search.api_key_env`). Needed only with `search.provider: tavily`. |
| `CLEF_URL` | the Clef endpoint for the live decider test |

## The Flight server

`ladybug-flight-server` lets other machines read an index and save into it. Its source is `../ladybug-adbc-rs`: the upstream project, [LadybugDB/ladybug-adbc-rs](https://github.com/LadybugDB/ladybug-adbc-rs), plus our patch. The patch adds a `transaction` action, bound parameters, read and write tokens, a larger message limit, and read-only plain queries. It is `src/ladygraph.rs` plus small edits to `server.rs`, `main.rs` and `Cargo.toml`. The folder's own `README.md` documents the action and the options. Reading also works against a stock upstream server. Saving needs the patched one.

The folder moved without its `target/` build directory, so there is no binary yet. To build it:

```bash
cd ../ladybug-adbc-rs
LBUG_BUILD_FROM_SOURCE=1 cargo build --release --no-default-features --bin ladybug-flight-server
# result: ../ladybug-adbc-rs/target/release/ladybug-flight-server
```

This needs Rust, CMake and a C++ compiler, and the first build takes about 20 minutes. Upstream forces Linux prebuilts through `.cargo/config.toml`. In this copy that file is already renamed to `.cargo/config.toml.off`, so the command above compiles the engine from source. To use the Linux and Docker route instead, rename it back.

Two things to know:

- The server and the `ladybug` Python package must be built on the same Ladybug engine version (0.23.1 here). Each new engine rewrites a file on the first write, and an older engine then refuses it.
- The tests and scripts find the binary by themselves once it is built. `tests/flight_server.py` looks at `LADYBUG_FLIGHT_SERVER`, then your `PATH`, then `<utils>/ladybug-adbc-rs/target/release/ladybug-flight-server`. `tutorial/10_stores/run_db.sh` uses `LADYBUG_FLIGHT_SERVER` if it is set and that same default path otherwise. Without a server binary, the Flight tests skip.

## Running the tests

```bash
python -m pytest tests -q
```

Tests that need a live service, a model file or a Flight server binary skip themselves. `tests/test_store_contract.py` runs the same scenarios on every store, and `tests/test_real_finance.py` is the live end-to-end test (it runs only with `LADYGRAPH_LIVE=1`).

## More documentation

| File | What it holds |
|---|---|
| [`CONTEXT.md`](CONTEXT.md) | the vocabulary |
| [`docs/INTERFACE.md`](docs/INTERFACE.md) | the interfaces, configuration, and the Gemini and Vertex sign-in |
| [`docs/DATA_STRUCTURE.md`](docs/DATA_STRUCTURE.md) | the records and the graph the index keeps (tree of contexts, concepts, evidence, relations), ownership, storage and search over them. It names no domain. Section 12 lists what is built and what is not. |
| [`docs/invariant.md`](docs/invariant.md), [`docs/PROBLEM_SPACE.md`](docs/PROBLEM_SPACE.md) | the invariants and the problem the index solves |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | the maintainers' log: what is built, measurements, open problems, next steps |
| [`docs/prompt.example.yaml`](docs/prompt.example.yaml) | the `prompt:` section for the finance deployment |
| [`docs/glossary_builder.example.yaml`](docs/glossary_builder.example.yaml), [`docs/gateway_contract.md`](docs/gateway_contract.md) | the term-list builder's config, and what the model endpoint behind it must provide |
| [`tutorial/12_retrieval/README.md`](ladygraph/tutorial/12_retrieval/README.md) | a walk through the build and search output |
