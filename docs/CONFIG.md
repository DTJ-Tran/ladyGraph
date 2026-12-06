# Configuring ladyGraph: `ladygraph.yaml` and the files beside it

A program is given one file, `ladygraph.yaml`. It holds the settings and names two data files that sit next to it. This page shows how to write
your own, section by section, and which other YAML files you may need. The minimal file below is tested: `tests/test_project_paths.py` loads it.

## 1. The files

| file | what it is | needed? | who writes it |
|---|---|---|---|
| `ladygraph.yaml` | the settings, and the paths of the files below | yes | you |
| `ontology.yaml` | the concept types and relation types your index may use | yes, to index | you |
| `glossary.yaml` | the term list the translator uses (source term -> English) | only if you translate | the term-list builder proposes it, a person approves it |
| a credentials file or environment variables | keys and gateway addresses | when a service needs a key | never in the YAML itself: the YAML names the variable |

Everything else (`prompt.example.yaml`, `extractor.example.yaml`, `entity_kinds.example.yaml`, `glossary_builder.example.yaml`) is an example of a
*section* of `ladygraph.yaml`, not a separate file to load.

**Paths.** A relative path in `ladygraph.yaml` is relative to the file's own folder, not to where you start the program. This holds for
`ontology:`, `glossary:`, `sources:` entries and the model and checkpoint paths in `extractor:`. A key that names a missing file is an error that
says which key and where it looked.

**Who wins** when a setting appears in several places: arguments passed in code, then `LADYGRAPH_EXTRACTOR` (for `extractor.kind` only), then the
file, then the defaults.

### What a sufficient folder looks like

`docs/example_project/` is a real folder you can copy. `tests/test_project_paths.py` loads it, so it stays correct.

```text
my_project/
├── ladygraph.yaml            the one file a program is given; every path in it is relative to this folder
├── ontology.yaml             ladygraph.yaml: `ontology:`   the types and relations (required to index)
├── glossary.yaml             ladygraph.yaml: `glossary:`   the term list (only if you translate)
├── notes/                    ladygraph.yaml: `sources[0].path: notes/*.md`   your documents
│   └── leave.md
├── models/                   only for local models; large files, kept out of version control
│   ├── gemma-4-E2B-it-gpu.litertlm     `extractor.llm.model`
│   ├── gliner_gpu.tflite               `extractor.ner.tagger.tflite`
│   └── gliner_small-v2.5/              `extractor.ner.tagger.tokenizer`
│       ├── tokenizer.json
│       └── gliner_config.json
└── glossary.proposed.yaml    written by the term-list builder, for a person to review (not something you write)
```

- **Required to index:** `ladygraph.yaml`, `ontology.yaml`, and a source (here `notes/`).
- **Optional:** `glossary.yaml` (translation only), `models/` (local models only; a hosted model needs none).
- **Not in the folder:** keys, which are environment variables, and the index store, wherever your program points it.
- **No model files?** Use `extractor.llm` with `backend: litellm` and delete the `ner:` section. The folder is then just the four files and `notes/`.

## 2. A minimal file

Create a folder with these files (`notes/` holds your markdown):

```yaml
# ladygraph.yaml                                          (the tested minimal file)
ontology: ontology.yaml
glossary: glossary.yaml           # leave out if you do not translate

prompt:
  domain: company HR policy notes
  word_language: English

sources:
  - name: notes
    kind: markdown
    scheme: notes
    path: notes/*.md
    split_level: 2

extractor:
  kind: llm_okf
  llm:                                # every kind needs a model: it reads the document and places each concept
    backend: litellm                  # a gateway you run (for example LiteLLM, serving any hosted model)
    model: my-model                   # the gateway's model name
    api_base: http://localhost:4000/v1
    api_key_env: LADYGRAPH_LLM_KEY    # the NAME of the environment variable that holds the key
  # A model file on this machine instead (the path is relative to this file):
  # llm: {backend: litert, model: models/gemma-4-E2B-it-gpu.litertlm, device: gpu}
```

```yaml
# ontology.yaml
types:
  rule: {description: A limit, condition or entitlement}
  unit: {description: A unit that acts or approves}
relations:
  APPROVED_BY: {description: A rule is approved by a unit, from: [rule], to: [unit]}
```

Without an `extractor.llm:` section (or an `llm=` argument in code) `build_extractor` stops with "no model", so a file that only loads is not yet a file that runs.

Check that it loads, from any folder:

```python
from ladygraph.project import project_paths, load_ontology
from ladygraph.sources.factory import load_sources
from ladygraph.extractors.prompt import load_prompt
from ladygraph.extractors.config import load_extractor_config

cfg = "path/to/ladygraph.yaml"
print(project_paths(cfg))                 # the resolved ontology and glossary paths
print(list(load_ontology(cfg).types))     # ['rule', 'unit']
print(list(load_sources(cfg)))            # ['notes']
print(load_prompt(cfg).domain, load_extractor_config(cfg).kind)
```

## 3. The sections

Each section is read on its own from the same file. `prompt:` and `extractor:` reject a key they do not know (a typo is an error, not a setting
that silently does nothing).

| section | what it sets | reference |
|---|---|---|
| `ontology:`, `glossary:` | paths of the two data files | section 4 below |
| `sources:` | where documents come from: `sql`, `json`, `markdown`, `pydantic` | the examples below; `docs/INTERFACE.md` §7 |
| `prompt:` | the wording of the extraction prompts: domain, languages, what to skip, one example | `docs/prompt.example.yaml` |
| `extractor:` | which extractor finds concepts (the feature flag), and its model and tagger | `docs/extractor.example.yaml`; README "Choosing the extractor" |
| `chunking:` (under a markdown source) | how a long, loosely structured text is cut into passages: heading ranks, stamps, repairs | `docs/chunking.example.yaml`; README "Long text, translation and verification" |
| `entities:` | codes and abbreviations a deployment names (document codes, form codes) | `docs/entity_kinds.example.yaml` |
| `glossary_builder:` | the authoring tool that proposes glossary entries; nothing here runs at index time | `docs/glossary_builder.example.yaml` |

**Keys such as `scope`, `store`, `embedder` and `timezone`.** The demo's `ladygraph.yaml` has them, but they are read by the demo script
(`demoGraphIndex/app/01_build_index.py`), not by a loader in the package. Writing them does nothing in your own program unless your program reads them.

### Sources: one example for each kind

`sources:` is a list. Each entry has a `name` (a label for logs), a `kind`, a `scheme` (how passage addresses start, such as `notes://`), and the
settings of its kind. This block holds one of each, and is tested: `tests/test_project_paths.py` loads it with `load_sources`.

```yaml
# sources.yaml                                            (the tested example: this list goes under `sources:`)
- name: notes                          # markdown: a folder, file or glob of .md files
  kind: markdown
  scheme: notes
  path: notes/*.md                     # relative to this file; {scope} is replaced by the scope being indexed
  split_level: 2                       # headings of this level start a new Document

- name: blueprint                      # json: a .json or .yaml file of rules, glossary entries, settings
  kind: json
  scheme: bp
  path: blueprints/{scope}.json
  rules:
    - {pointer: /glossary/*, kind: glossary, id: term, title: term}     # one Document per glossary entry

- name: settings                       # pydantic: a function returns a model, dumped and read like a json file
  kind: pydantic
  scheme: cfg
  provider: my_package.config:build_settings                            # package.module:function, called with the scope
  auto: {}                             # no rules written: the shape of the data decides what is knowledge

- name: documents                      # sql: documents and chunks mined from a database
  kind: sql
  scheme: db                           # passages: db://<scope>/<unit>#<anchor>
  document_scheme: dbdoc               # the document itself: dbdoc://<scope>/<unit>
  shape: assemble                      # assemble: many rows become one Document | map: one row is one Document
  connections:
    meta: {dsn: "env:META_DB_URL"}       # a URL, or env:NAME so the secret stays in the environment
  tables:
    documents: {connection: meta, key: document_id, columns: [document_id, scope_id, file_name, status]}
    chunks: {connection: meta, key: chunk_id, columns: [chunk_id, document_id, text, node_path, breadcrumbs]}
  queries:
    manifest: SELECT document_id AS unit, scope_id AS scope, file_name AS checksum, status FROM documents WHERE scope_id = :scope
    document: SELECT file_name, document_id AS unit, scope_id AS scope, file_name AS checksum, status FROM documents WHERE document_id = :unit
    passages: SELECT text, node_path, breadcrumbs FROM chunks WHERE document_id = :unit ORDER BY node_path
  map:
    title: file_name
    version: {file: [checksum], metadata: [status]}
    passage: {text: text, anchor: node_path, section: breadcrumbs}
```

| kind | the input | shape (default) | what you write |
|---|---|---|---|
| `markdown` | `.md` files with optional front matter | `decompose` | `path`, `split_level`, `target_chars`, `skip_status` |
| `json` | a `.json`, `.yaml` or `.yml` file | `map` | `path` and `rules` (or `auto: {}`) |
| `pydantic` | a function that returns a model | `map` | `provider` and `rules` (or `auto: {}`) |
| `sql` | databases | `assemble` or `map` | `connections`, `tables`, `queries`, `map` |

- **JSON and pydantic `rules`:** one rule per kind of entry. `pointer` picks entries (`*` takes every member), `kind` names them, `id` and `title`
  name the unit and its title, `where` filters, `fields` and `exclude` choose the text, `passage: field` gives one passage per field (a quote then
  points at one field) and `passage: entry` the whole entry as one. Also `words`, `declare`, `rewrite`, `labels`, `metadata`, `access_labels`,
  `valid_from` and `valid_until`; the full table is in `docs/INTERFACE.md`, "Flat sources". `auto: {}` replaces the rules by a reading of the shape.
- **SQL:** `manifest` must be cheap and return `unit`, a version column or checksum, and the same metadata and date columns as `document`, or every
  update sees a change. Queries use bound names (`:scope`, `:unit`), never formatted text. `passages_digest`, `replacements` and `relationships`
  are optional; the complete example, with two databases, is in `docs/INTERFACE.md` §7 and the notes under it in "SQL source config".
- **A source of a kind with no adapter** is skipped with a warning, not an error, so check the log if a source seems missing.
- **More than one source in one scope:** run them through `CombinedSource(*sources)` (`sources/combined.py`). Run separately into the same scope,
  the second would see the first one's documents as deleted and drop them. Two sources must not produce the same unit.

### Which keys `docs/INTERFACE.md` §7 shows that no loader reads

INTERFACE.md §7 shows `store`, `embedder`, `timezone` and `serve_min_trust` at the top of a `ladygraph.yaml`. I searched the package and the demo for
a reader of those keys and found none in the package: the demo script builds its store and embedder itself. They describe what a deployment
declares, but writing them does nothing unless your program reads them.

### Choosing the model: `extractor.llm`

| key | meaning |
|---|---|
| `backend` | `litellm` (a gateway you run), `gemini`, or `litert` (a model file on this machine) |
| `model` | litellm: the gateway's model name; gemini: a Gemini model name; litert: the path of a `.litertlm` file |
| `device` | `litert` only: `cpu`, `gpu` or `npu` |
| `api_base`, `api_key_env` | litellm: the address, and the *name* of the environment variable that holds the key |
| `temperature`, `max_output_tokens`, `timeout_s`, `attempts`, `backoff_s`, `repair_attempts` | request limits; defaults are fine to start |
| `thinking` | `default`, `off` or `on`: a thinking-off model is much faster for extraction |

### Choosing the extractor: `extractor.kind`

`llm_okf` is the default and needs only `llm`. `ner` and `translate_ner` also need an `ner:` section with the GLiNER model and the labels to ask for.
Switch one run without editing the file: `LADYGRAPH_EXTRACTOR=ner`.

```yaml
# extractor-ner.yaml                                      (the tested GLiNER section: it goes under `extractor:`)
kind: ner                                     # ner (tagger finds, model places) | translate_ner (tagger on a translation, below)
llm: {backend: litert, model: models/gemma-4-E2B-it-gpu.litertlm, device: gpu}
ner:
  tagger:
    tflite: models/gliner_gpu.tflite          # the converted GLiNER model
    tokenizer: models/gliner_small-v2.5       # the checkpoint folder it was converted from, or a Hugging Face name
    device: gpu                               # cpu | gpu
  labels:                                     # GLiNER label -> ontology type; only these are asked for
    organization: unit
    "performance indicator": rule
  threshold: 0.5
  window_words: 8
  overlap_words: 2
```

#### `translate_ner`: tag a translation, ground in the original

Use it when the tagger works in one language and the documents are in another. The passage is translated, the translation is tagged, and each
find is mapped back to a verbatim quote of the original. The model names and the wording are injected; every model is optional and falls back to
`extractor.llm`.

```yaml
# extractor-translate.yaml                                  (the tested section: it goes under `extractor:`)
kind: translate_ner
llm: {backend: litert, model: models/gemma-4-E2B-it-gpu.litertlm, device: gpu}     # places concepts; translates and quotes unless set below
ner:
  tagger: {tflite: models/gliner_gpu.tflite, tokenizer: models/gliner_small-v2.5, device: gpu}
  labels: {organization: unit, "performance indicator": rule}
translate:
  translation: {source_language: Spanish, target_language: English, domain: policy text}
  translate_llm: {backend: litert, model: models/gemma-4-E2B-it-gpu.litertlm, device: gpu}
  escalate_llm: {backend: litellm, model: big-model, api_base: "http://localhost:4000/v1", api_key_env: GATEWAY_KEY}    # only for a line that fails the check
  verify_llm: {backend: litellm, model: checker, api_base: "http://localhost:4000/v1", api_key_env: GATEWAY_KEY}       # reports errors; never edits
  min_chars: 3
  ignore: ['^[A-Z]{1,2}$']          # tagged spans to drop (stamps, form words)
```

- **Relations** (`ner`, `translate_ner`): a tagger names no relation, so one model call per document reads the text for them, with the same schema and checks
  as `llm_okf`. Set `relations_llm` (an `LlmConfig`, next to `llm`) to use another model; without it `llm` is used. `relations: false` turns the call off.
- **`tflite`:** the converted `.tflite` file. Relative paths are read from the folder of `ladygraph.yaml`.
- **`tokenizer`:** a local folder of the original checkpoint, which needs `tokenizer.json` and `gliner_config.json`, or a Hugging Face name such as
  `gliner-community/gliner_small-v2.5`. A name is looked up in `cache_dir`; add `local_files_only: true` to stay offline. If the folder lacks those
  files, loading falls back to the `gliner` package (slower, needs torch); `encoder_kind: tokenizers` makes that an error instead.
- **`labels`:** the words GLiNER is asked for, each mapped to an ontology type. Every type must exist in `ontology.yaml`. The model name is a
  zero-shot label, so write it the way the text would say it ("performance indicator"). The converted model carries 5 labels per call.
- **`window_words`:** the converted model takes about 15 words at a time, so text is cut into windows of this many words, `overlap_words` of which
  repeat.
- **Load time:** about 8 s on the GPU, mostly compiling the model; there is no torch in the default path.

## 4. The data files

**`ontology.yaml`.** `types:` maps a type name to a `description`. `relations:` maps a relation name to `description`, `from` and `to` (lists of
types; empty means any), and optionally `requires_actor` (`human` or `process`), `max_targets`, `max_sources`, `traverse`, `weight`, `limit_hint`.
Every type a tagger label maps to must exist here, or the extractor stops with an error that names it. The core loader reads this format
(`Ontology.load`). The demo's mined ontology has another shape and goes through its own converter.

**`glossary.yaml`.** Needed only when you translate.

```yaml
terms:
  - {vi: [licencia anual], en: annual leave, expect: [leave]}
  - {vi: [iva, impuesto al valor agregado], en: VAT, expect: [vat, value-added], status: proposed}
examples:
  - {vi: "...", en: "..."}
```

- `vi`: the source forms that trigger the term (matched ignoring case, in NFC). `en`: the wording shown to the model.
- `expect`: lower-case stems. When a `vi` form is in the source, one of them must appear in the English, or the translation is rejected.
- `ok_if`, `contamination`: stop a glossary word from being copied into an unrelated sentence. Set `contamination: false` for common words.
- `status`: `approved` (the check enforces it, the default) or `proposed` (shown to the model as a hint only). The builder writes `proposed`;
  a person changes it to `approved` after reading it.

## 5. Secrets

Never put a key in a YAML file. Put the *name* of an environment variable (`api_key_env`, `gateway.api_key_env`) and set the variable in the
shell. The builder refuses to print or write key values.

## 6. When it does not work

| you see | cause |
|---|---|
| `... is not a file (looked for <path>)` | the `ontology:` or `glossary:` path is wrong; it was resolved from the folder of `ladygraph.yaml` |
| a validation error naming a key | a typo or unknown key in `prompt:` or `extractor:` |
| `extractor.kind 'ner' needs an ner: section` | `ner` or `translate_ner` was chosen without `ner.labels` |
| `LADYGRAPH_EXTRACTOR='x': expected one of ...` | the variable holds a value that is not a kind |
| `no model: pass llm=... or set extractor.llm` | the extractor needs a model to place concepts, in every kind |
| `maps to types the ontology does not have` | a `ner.labels` value is not a type in `ontology.yaml` |
| a source is skipped with a warning | its `kind:` has no adapter |
