# LadyGraph interface

LadyGraph builds a concept index over knowledge that lives in other systems. The index stores **concepts**, the **relations** between them, **addresses** that point back to the source, and **fingerprints** that stand in for source text. It never stores source text.

A LadyGraph concept is an [OKF v0.2](https://github.com/GoogleCloudPlatform/open-knowledge-format/blob/main/SPEC.md) concept: a markdown file with YAML frontmatter. LadyGraph adds these things OKF does not have:

- typed relations,
- permanent concept ids,
- contexts,
- evidence checked against the source,
- incremental updates per change unit.

They live in extension keys and a sidecar manifest, so any OKF reader can still read the output.

Nothing in the core knows a domain. Concept types, relation types, the wording of prompts, the patterns for codes, the languages, the schemes of addresses and the schema of a source system are all data: an ontology file and a `ladygraph.yaml` per deployment, or a plugin. The examples below use a made-up documents system (documents, chunks, a glossary, a skill) so that they carry no deployment's vocabulary; replace the names with your own.

Anything specific to one system's schema is a plugin or a config file. The public contract is the bundle format: OKF files plus the `ladygraph/v1` manifest, defined by a JSON Schema. A system can produce an index without using the Python code.

Terms in **bold** are defined in [CONTEXT.md](../CONTEXT.md). Invariant numbers refer to [invariant.md](invariant.md).

## 1. Addresses

An address is a URI:

```
<scheme>://<scope>/<locator>#<anchor>
db://scope-a/DOC123#section-2/para-1   a passage in a document
dbdoc://scope-a/DOC123                 the document itself
cfg://scope-a/glossary/lead-time       a glossary entry
skill://scope-a/summarize-report       a skill
file://skills/review/SKILL.md          a file
```

In code, `Address` is a validated string, not a class. OKF requires `resource` fields to be URI strings, and addresses serve as keys. The validator puts every address in one canonical form: Unicode NFC, lowercase scheme, and consistent percent-encoding. That way the same address always compares equal. Resolvers that need the parts call `parse_address()`.

```python
Address = Annotated[str, AfterValidator(canonical_address)]   # core/address.py
```

A query against a data system is not an address scheme. It is a concept of `type: Attested Computation` (OKF §10), and other concepts link to it.

## 2. Ingestion

### Sources and shapes

A **Source** is one system LadyGraph reads from. Each Source has exactly one **Shape**:

| Shape | Source items → Documents | Example |
|---|---|---|
| **Assemble** | Many items form one **Document** | the chunk rows of a document + its `documents` row → one document |
| **Decompose** | One item yields many **Documents** | A long knowledge file → one per section |
| **Map** | One item is one **Document** whose meaning is what it is bound to | A glossary entry; a skill |

Every piece of knowledge reaches the extractor inside a **Document**. A row that belongs to no document is rejected and logged.

### Document

```python
class Passage(BaseModel):
    address: Address                # db://scope-a/DOC123#section-2/para-1
    text: str                       # as written (the chunk table's text column, never a normalized copy); never stored in the index
    fingerprint: str                # hash(faithful_normalize(text))
    section: str = ""               # heading / node_path; guides context choice

class DocVersion(BaseModel):        # the three-part version
    file: str                       # the source's version marker, e.g. a version number + checksum
    metadata: str                   # hash of every metadata field below
    passages: str                   # hash of passage fingerprints, in order

    def combined(self) -> str: ...

class Document(BaseModel):
    address: Address                # dbdoc://scope-a/DOC123
    scope: str                      # the partition (a tenant, a knowledge area); nothing crosses it
    unit: str                       # change unit id (here: the document id)
    shape: Literal["assemble", "decompose", "map"]
    version: DocVersion
    title: str
    passages: list[Passage]
    metadata: dict[str, Any] = {}   # guides context choice: topics, document group, document type
    access_labels: list[str] = []   # carried onto everything derived; never enforced here
    valid_from: datetime | None     # effective date; None = from publication
    valid_until: datetime | None    # the earlier of expiry and a valid replacement's effective date
```

### Which documents enter

Only **Valid** documents are indexed. The Source computes validity:

```
valid(doc, now) = published(doc) AND active(doc)
                  AND valid_from <= now < valid_until
valid_until     = min(expiry_date, effective_date of any valid R where AMENDS(R → doc, type = replacement))
```

- **Not yet effective:** not indexed. The update schedules its next run at the earliest upcoming `valid_from`.
- **Expired or replaced:** `valid_until` is written to the concept's evidence as OKF `stale_after`. Search drops it at that instant, before the update removes it.
- **Only amended:** stays valid.
- **Dates:** calendar dates in one system time zone, so a rule effective on 01/01 starts at local midnight. Today that zone is a single constant (`DEFAULT_TZ` in `core/validity.py`) that a deployment sets.
- **Still processing:** a document with an unfinished upload job is skipped, so its three version parts are never read mid-change.

### Document version

The manifest stores the three parts of each document's version. The update compares them part by part and does the least work that is correct:

| Changed | Action | LLM cost |
|---|---|---|
| Metadata only | Update access labels and validity. Re-open context choices for this document's passages | Context choice only |
| Passages only (re-OCR, re-chunk) | Compare passage fingerprints. Unchanged passages keep their pinned choices; new or changed passages are extracted | Proportional to the change |
| File | Same passage comparison | Proportional to the edit, not the document |

In a SQL source, metadata is read from the table that describes the document, not from the table that holds its chunks, so a metadata edit never reaches the chunk table.

## 3. Data model

### Concept

A **Concept** is one meaning of a word in a **Context**. It holds every word for that meaning.

```python
class Actorstamp(BaseModel):
    by: str                         # OKF §7 actor: "human:<id>", "process:<id>" or "<agent>/<version>"
    at: datetime

class Word(BaseModel):
    text: str
    kind: Literal["document", "user"]   # document word, or user word from a glossary entry
    generated: Actorstamp

class Evidence(BaseModel):          # one OKF `sources[]` entry
    id: str                         # footnote key in the body ([^id]); stable across rewrites
    resource: Address               # the passage
    passage: str                    # the passage's Fingerprint; ownership is per passage
    start: int                      # characters, in the faithfully normalized passage
    length: int
    fingerprint: str                # hash of those characters
    unit: str                       # change unit that contributed it
    access_labels: list[str] = []   # copied from the document
    stale_after: datetime | None = None   # the document's valid_until

class Relation(BaseModel):          # extension key `relations`
    type: str                       # declared in the ontology
    target: str                     # concept id; may not exist yet
    weight: float = 1.0
    evidence_ids: list[str] = []
    unit: str

class Concept(BaseModel):
    id: str                         # permanent, opaque, never reused (cpt_4e21)
    scope: str
    path: str                       # OKF id: /{scope}/{context path}/{slug}; changes on move
    type: str                       # OKF `type`, the only required field
    context: str                    # context id
    title: str                      # the word shown; a glossary's document word wins
    words: list[Word]
    description: str = ""           # one sentence; the text that gets embedded
    resource: Address | None = None # the asset the concept is, if any
    body: str = ""                  # LadyGraph's own writing, citing [^evidence-id]
    evidence: list[Evidence] = []
    generated: Actorstamp
    verified: list[Actorstamp] = []
    status: Literal["draft", "stable", "deprecated"] = "stable"
    relations: list[Relation] = []
    merged_into: str | None = None  # set on a Redirect left by a merge
    embedding: list[float] | None = None   # of "{title}. {description}", as a stored document; derived, never exported
    embedding_model: str = ""       # the vector space of `embedding`; search ignores a vector from another model
    extra: dict[str, Any] = {}      # unknown frontmatter keys, kept on round trip
```

- **Ids are opaque but derived.** A concept id is a hash of scope, context id and the founding word. A context id is a hash of scope, parent and the founding label. These fields never change after founding, so ids are permanent. A rebuild from the same pinned choices also gives the same ids (invariant 4).
- **Two words belong to one concept only on evidence:**
  - the same document word chosen into the same context,
  - a glossary entry,
  - a definition quoted from a document.

  Similarity alone only suggests a **Group**.
- **A concept's access labels** are the union of its evidence's labels. The reader uses them to filter concepts, not just passages.
- **`title`, `description` and `body` are LadyGraph's writing, not source text.** Evidence holds only positions and fingerprints.

### Context

```python
class Context(BaseModel):
    id: str                         # permanent, opaque (ctx_7f3a)
    scope: str
    parent: str | None              # None = top level of the domain; depth is open
    label: str                      # editable; a rename moves the directory, not the id
    description: str = ""
    metadata_seen: dict[str, list[str]] = {}   # metadata values of its occurrences; used to boost candidates
    embedding: list[float] | None = None
    embedding_model: str = ""       # re-embedded on model change; ids never move
    status: Literal["draft", "stable"] = "draft"
    created_at: datetime            # ties between candidates break on the older context

class ContextChoice(BaseModel):     # pinned, so rebuilds repeat it
    passage_fingerprint: str
    metadata_version: str           # a metadata change re-opens the choice
    word: str
    context: str
    generated: Actorstamp
```

To place an occurrence, the extractor works down one level at a time:

1. **Candidates** are the children of the chosen parent, starting at the domain root. Only scope is a hard filter.
2. **Rank** by vector similarity to the occurrence, plus a boost when the document metadata matches and a larger boost when the section matches. Ties break on the older id.
3. **Keep the top 3** at each level, so a near miss can still win below.
4. **The extractor chooses** among them, or creates a new draft context and says why. It reads the candidates' descriptions from the parent's `index.md`.
5. **Pin the choice.** A rebuild replays it, and the LLM runs only on new or changed passages.

A context gets children only when an admin decides or a quoted split supports it. The tree never deepens on its own.

### Skills and glossary entries

Both are **Map** documents.

- **A skill** is one whole document. Its **Serves** relations point to concepts or tasks, each backed by evidence from the skill's own "use when" text. Links an LLM proposes without that evidence stay `draft` until verified.
- **A glossary entry** never creates a concept. Its document word is looked up in the documents:
  - **Found in a concept:** the entry's user words are added to that concept (`kind: user`, actor `human:`).
  - **Found in a document but in no concept yet:** a concept is created from it, grounded by evidence of the document word.
  - **Found nowhere:** the entry is held unresolved, never served, and reported to the admin.
- **User words** are matched only against what users type, and only lead to the document word, never the reverse (invariant 10).

### Contribution and ownership

The exchange unit is what one change unit contributes:

```python
class Contribution(BaseModel):
    format: Literal["ladygraph/v1"]
    scope: str
    unit: str
    version: DocVersion
    replaces: list[str] | None      # passage fingerprints whose evidence this replaces; None = the whole unit
    access_labels: list[str]        # restamped on all of the unit's evidence
    stale_after: datetime | None    # likewise: the document's valid_until
    concepts: list[Concept]         # each carries only this unit's evidence and relations
    contexts: list[Context]         # contexts created while extracting this unit
    choices: list[ContextChoice]
```

A unit owns the evidence and relations it contributed, not the concepts. Within a unit, ownership is per passage, so re-extracting two changed passages leaves the evidence of the other thirty-eight alone. Applying a contribution has four steps:

1. Remove this unit's evidence for the passages in `replaces` (all of them when `replaces` is None), and the relations that lose all their evidence. Relations without evidence (structural ones from the database, such as `PART_OF`) are re-sent with every contribution, so they are always replaced.
2. Restamp all of the unit's evidence, kept and new, with the contribution's `access_labels` and `stale_after`. A metadata change therefore reaches evidence whose text didn't change.
3. Merge in the new concepts, creating ones that don't exist yet.
4. Check each concept left with no evidence:
   - If a `human:` actor verified it, mark it `deprecated` and log it.
   - Otherwise delete it, leaving a **Redirect** if it had been exported.

When two units give a concept different text, content from a `human:` actor wins. Otherwise the content with the newest `generated.at` wins. A merge of two concepts keeps the older id; the other becomes a **Redirect**.

### On disk

```
bundle/
  index.md                          # okf_version: 0.2
  log.md                            # created, deprecated, merged, moved, regenerated
  ladygraph.manifest.json           # format, scope, units: {unit: DocVersion}, ontology fingerprint
  scope-a/
    index.md                        # the top-level contexts: the extractor's first candidate list
    topic-1/
      index.md
      concept-x.md                  # id: cpt_4e21 in frontmatter
    topic-2/
      index.md
      sub-topic/
        concept-x.md                # a different concept: same word, different context
```

On export:

- Typed relations are written twice: in the `relations` frontmatter key, and as plain markdown links in the body.
- A moved concept or context leaves a stub at its old path (`type: Redirect`, `see: /new/path.md`).

## 4. Tolerance and serving rules

OKF requires readers to tolerate missing optional fields, unknown types and broken links (§6.1, §11). LadyGraph accepts any conformant concept. It applies its stricter rules only when deciding what search may return:

| Case | On import | In search |
|---|---|---|
| Unknown `type` | Kept as a generic concept | Served |
| Relation to a concept that doesn't exist yet | Kept as unresolved | Not followed until resolved |
| Relation type the ontology doesn't declare | Kept as an untyped link | Followed only when the query names it in `relation_types` |
| No evidence that verifies | Kept, set to `draft` | Not served (invariant 1) |
| `deprecated`, or all evidence past `stale_after` | Kept until the next update | Not served |
| Trust tier below the configured minimum | Kept | Not served (`serve_min_trust`) |

Access labels are not in this table. LadyGraph returns them on every concept and hit, and the **Reader** decides what each user may see.

## 5. Ontology

Each system supplies an ontology file. It declares concept types, relation types and constraints on them. Both lists are open: any string the ontology declares is valid. Contexts are not declared here. They live in the **Context registry**.

### A starting set

Three relations come from data the database already holds. `DEFINES` and `SERVES` are extracted.

```yaml
types:
  term:        { description: A word or phrase with a meaning in this domain }
  document:    { description: A document; resource is a dbdoc:// address }
  section:     { description: A section, clause or other part of a document }
  skill:       { description: A whole instruction used in a context }

relations:
  DEFINES:
    description: A passage gives the meaning of a term
    from: [section]
    to: [term]
    origin: llm
  PART_OF:
    description: Structural containment (clause, section, chapter, document)
    from: [section]
    to: [section, document]
    origin: chunks.parent_id, chunks.node_path
  AMENDS:
    description: One document changes or replaces another
    from: [document]
    to: [document]
    origin: document_amendments
    requires_actor: human           # invariant 7
  REFERENCES:
    description: One passage cites another
    from: [section]
    to: [section, document]
    origin: chunk_links
  SERVES:
    description: A skill applies when working with a concept or task
    from: [skill]
    to: [term, section, document]
    origin: the skill's own "use when" text
```

`AMENDS` carries `type: amendment | replacement` and the effective date. A replacement ends the replaced document's validity period (§2).

### Candidates

Add these when an eval question needs them:

| Relation | Meaning | Example |
|---|---|---|
| `APPLIES_TO` | Who or what a rule covers | Section 7 → "new employees" |
| `EXCEPTION_OF` | A clause makes an exception to another | Clause 3 → Clause 1 |
| `REQUIRES` | A condition or document that is needed | "Application" → "proof of identity" |
| `RESPONSIBLE_FOR` | A unit owns a process | Team A → "review procedure" |
| `HAS_LIMIT` | A term links to a limit, often an Attested Computation | "Daily quota" → the limit's computation |

### Rules for adding a relation type

- **Adding one is an ontology edit, not a code change.** The extractor reads the ontology.
- **Every type must answer a question search actually asks.** Add one at a time and measure each with eval.
- **Prefer types the database already holds.** They are accurate and cost nothing to extract.
- **A relation that breaks a constraint is rejected.** A type the ontology doesn't declare is kept as an untyped link (§4).

## 6. Pipeline stages

The update stage connects four interfaces: Source, Extractor, GraphStore and Resolver.

```python
class Source(Protocol):             # ingestion; batch; used only by update
    scheme: str
    shape: Literal["assemble", "decompose", "map"]
    def manifest(self, scope: str, now: datetime) -> dict[str, DocVersion]: ...  # valid units only; cheap
    def read(self, scope: str, unit: str) -> Document: ...
    def next_boundary(self, scope: str, now: datetime) -> datetime | None: ...   # earliest upcoming valid_from or valid_until

class Resolver(Protocol):           # search time; batched; used only by search
    scheme: str
    def resolve_many(self, evidence: list[Evidence], timeout_s: float) -> dict[str, Resolution]: ...

class Resolution(BaseModel):
    status: Literal["confirmed", "moved", "stale", "unconfirmed"]   # unconfirmed = timed out
    start: int | None = None        # new start when moved
    content: str | None = None      # passage text, only when the caller asked for it

class Extractor(Protocol):          # indexing; a document to concepts
    def extract(self, doc: Document, changed: set[str], ontology: Ontology,
                registry: ContextRegistry, pinned: list[ContextChoice],
                context_only: bool) -> Contribution: ...
    # `changed` = fingerprints of passages to work on; every other passage is left alone.
    # `context_only` = the text didn't change: re-choose contexts without re-extracting.

class GraphStore(Protocol):         # materialization
    def apply(self, contribution: Contribution) -> None: ...   # atomic; follows the ownership rules
    def drop_unit(self, scope: str, unit: str) -> None: ...
    def versions(self, scope: str) -> dict[str, DocVersion]: ...
    def pinned(self, scope: str, unit: str) -> list[ContextChoice]: ...
    def known_types(self, scope: str) -> dict[str, str]: ...   # concept id -> type, for relation checks
    def registry(self, scope: str) -> ContextRegistry: ...
    def search(self, q: Query) -> list[Hit]: ...
    def export(self, scope: str, path: Path) -> None: ...

EmbedKind = Literal["document", "query"]

class Embedder(Protocol):            # sync and async, like llm.LlmClient
    model: str                       # names the vector space; vectors of different models are never compared
    dimensions: int | None           # None until the first call, for an endpoint that reports its size then
    def embed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]: ...
    async def aembed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]: ...
```

Contract: one vector per text, in order. Every vector has `dimensions` values and unit length, so cosine is a dot product (a text with no content may embed to the zero vector). `kind` is "document" for stored text (concepts, contexts) and "query" for a search question; models with separate query and document prompts use it and the others ignore it. `embedding.check_vectors` verifies a batch against this, and every adapter calls it on what it gets back.

**Update** runs daily, and also at each document's next validity boundary. It does three things:

1. It compares `Source.manifest()` with `GraphStore.versions()`, part by part.
2. For each new or changed unit, it reads the document and decides what to run on and what to replace:
   - **New unit:** every passage; replace the whole unit.
   - **File or passages changed:** new or changed passages; replace those plus passages that disappeared.
   - **Metadata only:** passages whose pinned choice was made under other metadata, context only; replace those.

   It then validates and applies the result. A contribution whose `replaces` doesn't match is an extractor bug and stops the update.
3. For each unit that is no longer valid, it calls `drop_unit`. Every created, merged, moved, deprecated or deleted concept gets an entry in `log.md`.

**Resolver** confirms evidence in three steps:

1. Hash the faithfully normalized passage at `start`.
2. If that fails, slide across the passage looking for the fingerprint, and record the new `start`.
3. If the fingerprint is found nowhere, mark the evidence stale.

Faithful normalization means Unicode NFC and runs of whitespace collapsed; case, diacritics, punctuation, digits and symbols are kept. The lossy `normalize_text` used for matching user words is never used here.

The Resolver has its own connection pool and fails open on timeout. It is never asked about a document the Reader hasn't cleared.

| Interface | Implementations |
|---|---|
| `Source` | `SqlSource` (assemble; configured in YAML), `JsonSource` and `PydanticSource` (map; JSON Pointer per entry), `SkillSource` (map; whole skills), `MarkdownSource` (decompose; heading anchors); `CombinedSource` (several sources in one scope); `MarkdownSource` also takes `chunking:` to cut a long, loosely structured file into passages that carry their heading path (see "Long text, translation and tagger-based extraction") |
| `Resolver` | `PgResolver` (one query for many addresses), `BlueprintResolver`, `FileResolver` |
| `Extractor` | `LlmOkfExtractor` (LLM agent with the OKF skill), `DeclaredExtractor` (rules, glossary and taxonomy from config; no LLM; built, see "Declared concepts"), `OkfBundleExtractor` (reads a bundle another system wrote); `LexiconExtractor` and `ReadingExtractor` (see "Entity kinds" and "Reading of an entry"); `NerExtractor` (kind `ner`) and `TranslateNerExtractor` (kind `translate_ner`), chosen by `extractor.kind` (see below) |
| `GraphStore` | `LadybugEmbedded` (in-process), `LadybugFlight` (the `ladybug-adbc-rs` Flight SQL server). Both run the same Cypher. |
| `Embedder` | `LiteRtEmbedder` (EmbeddingGemma 270M `.litertlm` on this machine, 768 values, many languages read directly), and the test doubles `HashEmbedder` and `TableEmbedder`, all in `embedding/`. `VertexEmbedder` (Google embedding models; see "Embedder on Vertex AI"). Not written yet: an OpenAI-style `/v1/embeddings` endpoint. |

### Models, taggers, translation and chunking

The extractors above call a model through one of these interfaces. Neither imports a model SDK.

```python
class LlmClient(Protocol):          # llm/base.py: Gemini (ADK), a LiteLLM gateway, a local LiteRT-LM file
    model: str
    usage: LlmUsage
    def complete(self, system: str, prompt: str, schema: type[T]) -> T: ...         # a checked instance of `schema`
    async def acomplete(self, system: str, prompt: str, schema: type[T]) -> T: ...
    # also on the LiteRT client and the fake: def complete_text(self, system: str, prompt: str) -> str   (no schema)

class SpanTagger(Protocol):         # ner/base.py: GLiNER on LiteRT, and a scripted fake
    labels_per_call: int | None     # a model with fixed label slots; None = no limit
    def recognize(self, texts, labels, *, threshold=0.5, flat=True) -> list[list[Span] | None]: ...   # None = a text it cannot take
    # Span(start, end, text, label, score): offsets index the text AS PASSED, so pass `faithful(passage)` to get evidence coordinates
```

A fixed-size tagger answers `None` for a long text. `recognize_windowed` cuts it into overlapping word windows and moves the spans back. `spans_to_candidates` turns spans into the candidates the shared grounding step takes.

**Which extractor runs** is one setting, `extractor.kind` (or `LADYGRAPH_EXTRACTOR` for one run); `build_extractor` builds it from the config. `llm_okf` is the default. A `ner:` section alone switches nothing on.

| kind | who finds the concepts | what the model is asked |
|---|---|---|
| `llm_okf` | a model reads the document | to list concepts and relations; then to place each concept |
| `ner` | a `SpanTagger` on the original text | to place each concept; one call per document for relations |
| `translate_ner` | the tagger on a translation | to translate numbered lines, to name the original words behind each concept, to place each concept, and to find relations |

Everything after the concepts are found is shared and unchanged, so the kinds cannot drift: a candidate's `quote` is found in the passage as written by `locate_quote` (that is the evidence; a model never supplies a position), a model places the concept in the context tree, relations are checked against the ontology, and the result is validated. In the tagger kinds the relations call uses the same schema and checks as `llm_okf`, on `relations_llm` or else `extractor.llm`, and `relations: false` turns it off. In `translate_ner` a concept's word is in the tagger's language while its evidence is a quote of the original: a back-quote from the model is accepted only if it is in the segment and occurs once in the passage, otherwise the whole segment is the evidence.

`translation/` holds the parts, each usable alone: `AlignedTranslator` (segments with offsets, translated as numbered lines), `escalate` (a cheap step, a check, stronger steps only for what fails), `LlmVerifier` (a second model reports errors; a verdict that does not echo its source is not trusted, and a verdict never edits or marks anything verified). `chunking/` cuts long text by a rank-based heading stack; every language- or document-specific pattern is config (`chunking:`). `compare_extractors` runs two extractors on one document and reports where they differ, without writing to a store.

## 7. Configuration

Each system that uses LadyGraph keeps its config in its own repository, next to the schema it describes. The sections of a `ladygraph.yaml` that exist now are `sources`, `entities`, `prompt`, `extractor`, `glossary_builder`, `ontology` and `glossary` (the last two name files). A relative path in it is relative to the file's own folder. [CONFIG.md](CONFIG.md) shows how to write one, and the example below illustrates a two-database SQL source, a config source and a skill source. `store`, `embedder`, `timezone` and `serve_min_trust` show what a deployment declares; the package has no loader for those four yet, so your program reads them (see CONFIG.md):

```yaml
# ladygraph.yaml
ontology: ontology.yaml
store:    { kind: ladybug_flight, uri: grpc://ladygraph:50051 }
embedder: { kind: vertex, model: text-embedding-004, dim: 768 }
timezone: UTC                         # one system time zone
serve_min_trust: unverified

sources:
  - name: documents                     # label of this source (logs, errors); not a database name
    kind: sql
    scheme: db                          # passage addresses: db://<scope>/<unit>#<anchor>
    document_scheme: dbdoc              # the document's own address: dbdoc://<scope>/<unit>
    shape: assemble                     # many rows -> one Document

    # 1. Connection: one entry per database; values come from the environment
    connections:
      meta:    { dsn: env:META_DB_URL }
      content: { dsn: env:CONTENT_DB_URL }

    # 2. Schema: the tables mined, their keys, and how they relate
    tables:
      documents:
        connection: meta
        key: document_id
        columns: [document_id, scope_id, file_name, doc_type, access_level,
                  group_name, topics, effective_date, expiry_date, status]
      document_versions:
        connection: meta
        key: [document_id, version_number]
        columns: [version_number, checksum]
      document_amendments:
        connection: meta
        columns: [document_id, amended_by, amendment_type, effective_date]
      chunks:
        connection: content
        key: chunk_id
        columns: [chunk_id, document_id, text, node_path, breadcrumbs]   # text as written, never a normalized copy

    relationships:                      # cardinality, source -> target
      - { from: documents.document_id, to: document_versions.document_id,    cardinality: 1:N, pick: latest }
      - { from: documents.document_id, to: chunks.document_id,             cardinality: 1:N, order_by: node_path }
      - { from: documents.document_id, to: document_amendments.document_id,  cardinality: 1:N }

    # 3. Mining queries: named parameters, never string-formatted.
    #    A query runs on `connection` (default: the first one declared). `manifest` and `document`
    #    must return the same version, metadata and date columns, or every update would see a change.
    queries:
      manifest: |                       # cheap; one row per active document, latest version
        SELECT d.document_id AS unit, d.scope_id AS scope, v.version_number, v.checksum,
               d.doc_type, d.access_level, d.group_name, d.topics,
               d.effective_date, d.expiry_date, d.status
        FROM documents d
        JOIN document_versions v ON v.document_id = d.document_id
         AND v.version_number = (SELECT max(version_number) FROM document_versions
                                 WHERE document_id = d.document_id)
        WHERE d.scope_id = :scope AND d.status = 'active'
          AND NOT EXISTS (SELECT 1 FROM upload_jobs j
                          WHERE j.document_id = d.document_id AND j.status IN ('pending','processing'))
      document: |
        SELECT d.file_name, d.document_id AS unit, d.scope_id AS scope, v.version_number, v.checksum,
               d.doc_type, d.access_level, d.group_name, d.topics,
               d.effective_date, d.expiry_date, d.status
        FROM documents d
        JOIN document_versions v ON v.document_id = d.document_id
         AND v.version_number = (SELECT max(version_number) FROM document_versions
                                 WHERE document_id = d.document_id)
        WHERE d.document_id = :unit
      passages:
        connection: content
        sql: |
          SELECT text, node_path, breadcrumbs
          FROM chunks WHERE document_id = :unit ORDER BY node_path
      passages_digest:                  # optional: lets `manifest` detect chunk changes without reading text
        connection: content
        sql: |
          SELECT document_id AS unit,
                 md5(string_agg(md5(text), '' ORDER BY node_path)) AS digest
          FROM chunks GROUP BY document_id
      replacements: |                   # all replacing documents in the scope, one query
        SELECT a.document_id AS unit, a.effective_date
        FROM document_amendments a JOIN documents d ON d.document_id = a.document_id
        WHERE d.scope_id = :scope AND a.amendment_type = 'replacement'

    # 4. Mapping: query columns -> Document fields (left: a Document or Passage field, right: a column)
    map:
      title: file_name
      metadata: { topics: topics, group: group_name, doc_type: doc_type }
      access_labels: [access_level]
      valid_from: effective_date
      valid_until: expiry_date          # the adapter takes the earlier of this and any `replacements` date
      version:
        file: [version_number, checksum]            # -> DocVersion.file
        metadata: [doc_type, access_level, group_name, topics, effective_date, expiry_date, status]
                                                    # columns hashed into DocVersion.metadata
      passage: { text: text, anchor: node_path, section: breadcrumbs }

  - name: settings
    kind: json                      # or `pydantic` with `provider: package.module:function` (see "Flat sources" below)
    scheme: cfg
    path: config/{scope}.json   # relative to this file; {scope} is the scope being indexed
    rules:
      - pointer: /glossary/*        # one change unit per entry
        kind: glossary
        id: term
        title: term

  - name: skills
    kind: sql
    scheme: skill
    shape: map                          # one skill = one Document, never decomposed

    connections:
      meta: { dsn: env:META_DB_URL }

    tables:
      skills:
        connection: meta
        key: skill_id
        columns: [skill_id, scope_id, label, description, instruction, status]

    queries:
      manifest: |                       # no version column exists, so the checksum is a hash of the content
        SELECT skill_id AS unit, scope_id AS scope,
               md5(concat_ws('|', label, description, instruction)) AS checksum
        FROM skills WHERE scope_id = :scope AND status = 'approved'
      document: |                       # must return the same `checksum` as `manifest`
        SELECT label, description, instruction,
               md5(concat_ws('|', label, description, instruction)) AS checksum
        FROM skills WHERE skill_id = :unit

    # Mapping: query columns -> Document fields (left: a Document or Passage field, right: a column)
    map:
      title: label
      version:
        file: [checksum]                # from `manifest`; it already hashes label, description and instruction
      passage: { text: instruction }    # the whole skill is one passage; no anchor or section
    serves_from: description            # the "use when" text that backs SERVES
```

### LLM sign-in (Gemini, Google service account)

`LlmConfig` (`llm/base.py`) picks the backend and, for `gemini`, who the client signs in as. A config holds no secret: only a file path, or the name of an environment variable. It can be printed, logged and committed.

```yaml
llm:
  backend: gemini
  model: gemini-2.5-flash
  auth: service_account                       # environment (default) | api_key | service_account
  service_account_file: ~/keys/ladygraph.json # or: service_account_json_env: LADYGRAPH_SA_JSON (CI secret)
  project: my-billing-project                 # optional; default is the project_id inside the key
  location: us-central1                       # Vertex AI region, or "global" (default)
```

| `auth` | Signs in with | Needs |
|---|---|---|
| `environment` | as `genai.Client(...)`. With `project` or `location` set: Vertex AI and the machine's default Google login (`gcloud auth application-default login`). With neither: `GOOGLE_API_KEY` or `GOOGLE_GENAI_USE_VERTEXAI` | nothing (the default) |
| `api_key` | a Gemini Developer API key | `api_key_env` |
| `service_account` | a service account on Vertex AI, scope `cloud-platform` | exactly one of `service_account_file`, `service_account_json_env` |

- A half-written sign-in is refused when the config loads (a service account with the `litellm` backend, both key sources, a missing `api_key_env`, service-account fields under another `auth`).
- Building the client reads the key and makes no network call. The token is fetched with the first request.
- Errors name the file or variable. They never include the key.
- The service account needs the Vertex AI User role (`roles/aiplatform.user`) on the project.
- Tested offline with a throwaway key (`tests/test_llm.py`). The default-login route (`project` and `location` only) was run once against real Vertex AI (`tutorial/08_extractors/hello_llm_gemini.py`). The service-account route has not been tried with a real key.

### Embedder on Vertex AI (`embedding/vertex.py`)

`VertexEmbedder` implements `Embedder` over Google's embedding models. It signs in with the same fields as the LLM client (above), so a config holds no secret.

```python
from embedding import VertexEmbedder, VertexEmbeddingConfig
embedder = VertexEmbedder(VertexEmbeddingConfig(
    model="gemini-embedding-001", project="my-project", location="us-central1", dimensions=768))
# or auth="service_account", service_account_file="~/keys/ladygraph.json"
vectors = embedder.embed(["text one", "text two"])                  # stored text: task RETRIEVAL_DOCUMENT
query = embedder.embed(["the question"], kind="query")              # a question: task RETRIEVAL_QUERY
```

| Model | Sizes | Region that worked in the test project | Default batch |
|---|---|---|---|
| `gemini-embedding-001` | up to 3072 | `us-central1` (404 in `global`) | 1 (Google: one text per request) |
| `gemini-embedding-2` | up to 3072, 8192 tokens | `global` (404 in `us-central1`) | 5 |
| `text-multilingual-embedding-002` | 768 | `global` and `us-central1` | 5 |
| `text-embedding-005` (English) | up to 768 | `global` and `us-central1` | 5 |

A 404 "Publisher model ... not found" almost always means the wrong `location` for that model. Availability can differ in your project: check before you build an index.

What the adapter does, each from a measurement on Vertex AI:
- **One content per text.** `gemini-embedding-2` returned one vector for two plain strings. The adapter wraps every text in its own `Content` and refuses an answer whose count differs from the request.
- **Normalizes.** `gemini-embedding-001` at 768 values returned vectors of length 0.59. Every vector is scaled to length 1, as the contract requires. A NaN or infinite value is refused first, because normalizing would hide it.
- **Blank text** is not sent and embeds to the zero vector.
- **Retries** a 429, 408 or 5xx with doubling waits. A 400, 401, 403 or 404 fails at once.
- **The vector space** is named `vertex/<model>[@size][+raw]`. A different model, size or task setting is a different space, and its vectors must never be compared with the others.
- Google's page also states up to 250 texts and 20,000 tokens per request, 2,048 tokens per text (longer text is cut silently unless `auto_truncate: false`). The default batch of 5 is cautious. Raise `batch_size` if you need speed.

Checked live on three models with one non-English question and a few passages: the right passage ranked first on each, which is one example and not a benchmark. Quality on your corpus still needs your own evaluation questions. Tested offline with a fake client (`tests/test_vertex_embedder.py`). The service-account route has not been tried with a real key.

### Ontology vs source config

The ontology YAML (§5) is not a schema parser. It says which concept types and relations are allowed, and it is checked in Python by `validate_contribution`. It never reads SQL or a database. Its `origin` field is documentation only.

To rebuild a **Document** from database rows, a `Source` adapter needs the source config above: which table holds the document, which holds its chunks, and which columns become each `Document` field. Without it the adapter can't assemble a document.

| Config | Answers | Read by |
|---|---|---|
| Ontology (§5) | What types and relations are allowed | `core/ontology.py`, the validator |
| Source config (§7) | Where the data lives and how rows become a `Document` | A `Source` adapter (`manifest`, `read`) |

Status: the `Source` protocol is in `core/pipeline.py`. `sources/sql.py` implements it for `kind: sql`. `sources/json.py`, `pydantic.py` and `markdown.py` implement it for `kind: json`, `pydantic` and `markdown` on top of `sources/flatten.py` (see "Flat sources" below). The table and column names above are from this design and have not been checked against the live database.

### SQL source config

Status: implemented in `sources/sql.py` and tested against SQLite in `tests/test_sql_source.py`. The queries use Postgres functions (`md5`, `string_agg`) and have not been run against a production database, and the table and column names above are an illustration, not checked against any real schema.

A `kind: sql` source declares four things, numbered in the config above: where to connect (`connections`), which tables it mines and how they relate (`tables`, `relationships`), the queries that read them (`queries`), and how query columns become `Document` fields (`map`).

Notes:

- **Two databases can't be joined in SQL.** `documents` is in the `meta` database and `chunks` is in the `content` database. The adapter runs the `document` and `passages` queries separately and joins them on `unit` in Python. A `JOIN` inside a query works only between tables on the same connection.
- **`relationships` is declarative.** Nothing in SQL enforces it. It documents the keys and cardinality, tells the adapter to read the latest version only (`pick: latest`), and can back a startup check. It is not needed to run the queries.
- **What `map` fills and what the adapter computes.** `map` supplies `title`, `metadata`, `access_labels`, `valid_from`, `valid_until`, the version parts and the passage text, anchor and section. The adapter computes the rest: `scope` and `unit` come from the `manifest` columns, `shape` from the config, `address` as `dbdoc://{scope}/{unit}`, each `Passage.address` as `db://{scope}/{unit}#{anchor}`, `Passage.fingerprint` with `passage_fingerprint(text)`, and `version.passages` with `DocVersion.of_passages(...)`.
- **Two schemes.** `scheme` addresses passages (`db://`) and `document_scheme` addresses the document (`dbdoc://`). When `document_scheme` is absent the document uses `scheme`, as `skills` does.
- **`passages_digest` keeps `manifest` cheap.** `DocVersion.passages` must be the same from `manifest` and `read`. With the digest query both use the database's own hash of the chunk texts, so no text is read to detect a change. Without it, a source with a `passages` query reads every unit's chunks in `manifest`; a source with neither treats the whole document as one passage.
- **Parameters are bound** (`:scope`, `:unit`), never formatted into the query text. Table and column names come from this config, which is trusted, and never from user input.
- **`scheme` and `shape` belong to the source entry, not the adapter class.** The same SQL adapter serves `documents` (`db`, `assemble`) and `skills` (`skill`, `map`).
- **Startup check (suggested).** For each configured table, run `SELECT <columns> FROM <table> LIMIT 0` and fail fast on a wrong name.

### Flat sources: JSON, pydantic and markdown

Status: implemented in `sources/flatten.py`, `json.py`, `pydantic.py` and `markdown.py`, tested in `tests/test_flat_sources.py`, with a runnable example in `tutorial/04_sources/flat/`. They have not been run against a live production system.

The input here has no schema: rules, a glossary, settings, skill routing, notes. Every kind of input goes through the same two steps.

```
raw input (JSON or YAML file, pydantic model, markdown files)
   --Flattener-->   Record   (one change unit: unit id, title, metadata, passages of plain text)
   --FlatSource-->  Document (version, validity, addresses, as for any Source)
```

A `Flattener` (`flatten(scope, raw) -> list[Record]`) is the interface to implement for a new kind of input. `FlatSource` is the only `Source` that reads Records, so versions, validity periods and addresses are computed in one place.

**Normalizing.** Text is NFC and trimmed, numbers and dates become text, booleans become "yes" and "no", and empty values (`None`, `""`, `[]`, `{}`) are dropped. Nested objects become `a.b: value` lines and lists of scalars become `a: x; y`. The output is deterministic, because the Resolver reads it again at search time and compares fingerprints.

**Rules choose what to ingest (`json`, `pydantic`).** One `EntryRule` per kind of entry:

| Key | Meaning |
|---|---|
| `pointer` | JSON Pointer. `*` picks every member: `/rules/*` gives one Document per rule |
| `kind` | `rule`, `glossary`, ... Becomes metadata `kind` and the passage section, so entries of one kind meet in one context |
| `id`, `title` | The field that names the unit, and the field used as the Document title. The id stays out of the text when the title is another field |
| `where` | Keep only entries whose fields equal these, for example `{enabled: true}` |
| `fields`, `exclude` | Which fields become text. Default: all, in file order |
| `passage` | `field` (default): one passage per field, so a quote points at one field. `entry`: the whole entry is one passage, which reads like a paragraph and gave fewer, less fragmentary concepts in a first test (29 against 38, see PROGRESS) |
| `render` | `{markers: dnf}` writes marker clauses (`a & b & !c`, the marker syntax of one deployment's routing rules, OR-ed in a list) as a sentence: `mentions "a" and "b" but not "c"` |
| `labels` | A readable label for a cryptic field name, for the extractor |
| `metadata`, `access_labels`, `valid_from`, `valid_until` | Field names that fill those Document fields |

Each field of an entry is one passage, so a quote points at one field (`cfg://scope-a/rules~refund#markers`). A unit is `<path before the entry>~<slug of the id>`, so reordering a list changes nothing, and two entries with the same id both stay (`-2` suffix). Without `rules`, every top-level member of the input is one entry.

**Several sources in one scope.** `run_update` compares a source's manifest with every unit stored in the scope, so a second source run into the same scope would see the first one's units as deleted and drop them. `CombinedSource(*sources)` (`sources/combined.py`) presents them as one: the manifest is the union, `read` goes to the owning source, and two sources that produce the same unit raise an error. Search still resolves evidence through each source's own Resolver, keyed by its scheme.

**Auto mode (`auto: {}`).** For a file nobody wrote rules for, `AutoFlattener` (`sources/auto.py`, `signals.py`) reads the shape of the data and the words of the field names, so the same code serves any config in any domain. Entries are the objects that are items of a list; all other leaves form one `profile` entry. A leaf scores from its value (flag, number, time, address and code words -2 to -3; a phrase +2; a sentence or a vocabulary list +3) and its name (+1 for `label`, `markers`, `aliases`, `options`, `note` and similar stems; -1 for `enabled`, `max`, `route`, `id` and similar words), plus 5 for referring to another entry by id and 3 for a term another entry defines. A leaf scoring 2 or more is kept, exactly 1 goes to the Decider (or is dropped without one), and less is dropped. Then: an entry with a `kind: secret`-style field is skipped (or kept with that value as its access label, `protected: label`); a long text that is the sum of smaller texts, or a repeat of one, is dropped; an entry with nothing but its label is dropped; texts of `judge_min_words` or more (default 12) go to the Decider as "domain knowledge or an instruction to an assistant", answered once per text and saved by fingerprint; and the output is normalized (contact details masked, markers written as words, ids written as titles). Units are `<list name>~<slug of the id or title>`. With no field named like a title, the first short text of the entry is its title, so an FAQ entry is named by its question. `python -m sources.auto --file <config>` prints every decision with its reasons and asks no model.

**Declared concepts.** A routing rule, a glossary term or a taxonomy already says what it is called and which words people use for it, so it needs no LLM. `Document.declared` (`core/model.py`: `word`, `kind`, `type`, `keywords`, `facts`, `source`) is set by `AutoFlattener` for an entry with a title and at least one keyword list and no text of `judge_min_words` or more, and by an `EntryRule` with `declare: true` and `words: [fields]`. `DeclaredExtractor` (`extractors/declared.py`) makes one Concept per such Document: the title is a Document word (`process:declared/1`), each keyword is a User word stamped `human:<source>` (the validator requires that for User words), the description is the entry's other lines plus a sample of the keywords (what the vector and the Decider read), and the evidence is the title in the passage. Its context is a top-level context named after the list the entry came from, reused when it exists. `DeclaredOrLlm` sends declared Documents to it and the others to the LLM extractor. A keyword may be a clause: `&` joins terms that must all appear, a leading `!` forbids a term, and a clause with no positive term never matches (`core/words.py`, the marker syntax a deployment's route planner already used).

**Search by declared words.** `Searcher` now matches the question against User words (`SearchConfig.word_match`, default on). A concept with a matching word is returned with score `word_score` (0.9) unless the Decider scored it higher, and its path is `query -> word:<word> -> concept`. Matching is lossy on purpose (`for_matching`: case, accents and punctuation ignored), whole words only, and a term shorter than two characters never matches. Document words, the ones an LLM finds, are not matched, so search over LLM-made concepts is unchanged. Before this, `Concept.words` was stored and merged but never read by search.

**Contact details.** An e-mail address or phone number is context for a concept, not a concept and not something to hide by default. Inside a kept entry it stays as a context line (value kind `contact`, kept because the entry has content) and, for a declared entry, goes into the concept's description through `facts`. `core/redaction.py`'s `only_contact_detail` makes an extractor refuse a candidate whose name or quote is only an address, a number or a mask, so an address never becomes a concept, and a contact is never forced into one either. `LlmOkfExtractor` attaches the sentence that holds a contact (`contact_sentences`, found in the normalized passage) as an extra Evidence of the larger concept it elaborates: the concept of the same passage whose own quote overlaps it or is nearest, one before it preferred, because a sentence usually continues the one above. A passage with no concept has nothing to attach to, and the same evidence is never added twice. Search returns it only when `SearchConfig.max_evidence` is above 1. Evidence does not affect ranking, which reads a concept's title and description, so the same step adds one fixed note (`CONTACT_NOTE`) to the host's description and rebuilds its vector. The note names the kind of context and holds no source text, so the index still points and never copies. `AutoConfig.redact: [email, phone]` masks them (`[email]`, `[phone]`) for a deployment that must not send them to a model. It is off by default.

**Possible misses.** `python -m sources.auto --file <config> --misses` lists dropped fields whose value reads as language, excluding drops that were meant (protected entries, copies, repeats, instructions), and exits 1 when there are any. `AutoConfig.knowledge_names` beats the built-in system words.

**Triage (optional).** `triage: {cache: triage.json}` on a json or pydantic source lets a `Decider` judge the fields the rule does not mention (`sources/triage.py`). It asks one `pick` question per (entry kind, field name, kind of value), with the options `knowledge` and `setting`, never per value. The English description of the value kind ("an e-mail address", "a yes or no switch") is sent, not the value. Decisions are written to the cache file, and later runs read only that file, so the flattened text stays identical and the Resolver's fingerprints keep matching. It fails open: a field is dropped only when `setting` wins with a probability of at least `drop_threshold` (default 0.7). Fields named in `fields`, `render`, `labels` or `metadata`, and the title, are never judged. Fill the cache once with `python -m sources.triage --config <file> --scope <scope> --decider lite|clef|vertex`.

**Markdown (`decompose`).** Front matter gives `title`, `access_labels` (or `confidentiality`), `valid_from` (or `effective_date`), `valid_until` (or `expiry_date`) and `status`; a `draft` or `deprecated` file is skipped; every other key is metadata. Headings split the file into Documents at `split_level`, code fences are respected, and neighbouring blocks under one heading are joined up to `target_chars`. The unit is `<file>~<heading slug>` and anchors are `<heading slug>/p<n>`, so a new paragraph under one heading does not move the anchors under the others.

**Versions.** `file` hashes the title, anchors and text, so any edit replaces the unit. `metadata` hashes metadata, access labels and validity, so a change there only re-opens context choices.

**Pydantic.** `provider: package.module:function` is called with the scope and returns a model. It is dumped with `model_dump(mode="json")`, so the same rules work on a file or on the model. Values equal to their default stay, because a default such as `route: direct` is still a setting; `exclude_defaults: true` leaves them out.

The LadyGraph core never imports the application that calls it. That application needs only an adapter that turns its own retrieval plan and the user's clearance into a `Query`.

### Reading of an entry (`rewrite: true`)

A flattened entry is `label: value` lines. A rule (or `auto:`) with `rewrite: true` makes `ReadingExtractor` (`extractors/reading.py`) ask the LLM, once per entry, to write it as cohesive prose. The extractor reads that text next to the passages (`Document.reading`). It is context and never evidence: quotes must still be copied from the passages, because the Resolver reads those again from the source at search time. A quotation is never rewritten and never shown to the model as a quote: each one is masked as a token `[[Q1: term]]`, the model places the tokens in its prose, and the original (quotation marks included) is put back character for character, whatever the model wrote inside the token. A rewrite that leaves a token out is asked again once, and a failed or still wrong rewrite is dropped, so the entry is extracted from its passages as before. A declared entry never goes through it.

Text in quotation marks is what a person wrote as a term. Each quoted term becomes a User word (stamped `human:<source>`) on the concept whose evidence is nearest, and `mentions "a" and "b" but not "c"` (a `render: dnf` field) becomes the clause `a & b & !c`. Give `ReadingExtractor` its own client with a small `max_output_tokens` (768 is plenty: a reading is 150 to 250 tokens) and `thinking="off"`, so a bad answer fails in seconds and not after the extraction client's much larger cap. The thinking switch matters on Gemini, which counts its thinking tokens against the cap: with it on, 768 cut the answer off mid-string. The source makes no LLM call, the reading is made only for a unit that is being extracted, and turning `rewrite` on reopens the unit while leaving the version hash of every entry that does not use it unchanged.

### Entity kinds (`entities:`)

An optional section of the ingestion config that names things a deployment's documents contain and explains them: document codes, form codes, decision numbers, abbreviations. It sits next to `sources:` and is read by `sources/entities.py` (`load_entities`, `EntityEngine`, `Lexicon`). A kind is data, so a new kind is a new entry and no code.

```yaml
entities:
  order: [form_code, document_code]          # who owns a piece of text first; a composite kind goes before the kind inside it
  kinds:
    document_code:
      answer: title                          # title | expansion
      pattern: '(?<![\w.])(?P<doc>[A-Z]{1,3}[.\-][A-Z]{2,3}[.\-]\d{3})(?![\w])'
      key: [doc]                             # named groups that identify it; F02 of two documents are two entries
      classes: {from: doc, by_prefix: {PR: process}}
      title: {strip: [numbers, extension, kinds], min_words: 2, reject: ['^step\b']}
      resolvers:                             # tried in order; the first one that answers wins, the others are kept for agreement
        - {type: metadata, code: doc_code}
        - {type: text, pattern: '(?P<title>[^.;\n]{10,160}?)\s*\(Code:\s*{self}\)'}
```

Keys fold case, accents and separators the same way keyword matching does, so `REF.AB.010` and `RÉF.AB.010` are one entry. The `metadata` resolver reads `Document.metadata[code]`, so a SQL source supplies it with `map.metadata`. An answer is always a short title or expansion with a pointer (address, span, fingerprint), never copied source text. The full example is `docs/entity_kinds.example.yaml`; the command is `python -m sources.entities --config <yaml> --scope <scope> [--kind K] [--unresolved]`. 

**Entries as concepts (`concepts:`).** With a `concepts:` section, `LexiconExtractor` (`extractors/lexicon.py`) wraps any extractor and adds to each document's own contribution a concept for every code the document mentions that deserves one, and `REFERS_TO` links from the document's concepts to them. A concept is titled by the code as first written (the title makes the id, so it must not change when a meaning is reworded), described by one sentence with the meaning and the code (`describe_resolved`, or `describe_unresolved` when no document spells it out), carries the code as a user word stamped `human:<actor>` (the person who wrote the pattern defined it), and has as evidence the written meaning first and up to `evidence_per_document` other mentions. One code is one concept: every document's contribution carries only its own evidence and the store merges them. Contexts are one top-level context per kind, named by the kind's `label`.

Which entries get a concept: not a hub (in more than `max_share` of passages), and when no meaning was found, at least `min_passages_unresolved` passages and not an all-caps word that is also written normally `lowercase_words` times (a code that is also an ordinary word, in capitals). A kind can opt out with `concept: false`. A document concept gets `REFERS_TO` a code its passage mentions when the code is in the concept's own title or description, or when the concept is the heading of its passage (its evidence starts in the first `heading_chars`) and the passage mentions at most `max_codes_in_passage` codes; at most `max_links` per concept. A code with no meaning and no link in a document gets no concept there. Declare the relation in the ontology with `origin: entities`, which also keeps it from being offered to the LLM:

```yaml
relations:
  REFERS_TO: {description: A concept's passage mentions a code that has its own concept, to: [term], origin: entities}
```
```python
engine = EntityEngine(load_entities("ladygraph.yaml"))
lexicon = engine.build(documents)                       # every document of the scope: cheap, no LLM
extractor = LexiconExtractor(LlmOkfExtractor(llm, embedder=embedder), engine, lexicon, embedder=embedder)
```
The defaults were tuned on one corpus (docs/PROGRESS.md), so check them on yours; the numbers are in the example config. Known limit: a merged concept's first evidence is the first unit's, not necessarily the one that holds the meaning, so a question about a code can find the right concept and show another mention; the extractor puts the meaning first inside its own contribution, and guaranteeing it across units is for the store.

## 8. Query interface

**Relevance gate (optional).** `SearchConfig.min_cosine` (default `None`, off) compares the question's vector with every servable concept's vector. When the best cosine is below it, the search returns nothing and makes no Decider call, because `pick` only ranks options against each other and a small or vague set always has a winner. The concepts whose declared word is in the question (a human-declared User word, see "Declared concepts") are still returned, and only those. The gate needs an embedder and is ignored without one. A cosine has no fixed meaning: it depends on the embedder and on what the index holds, so `retrieval.calibrate(searcher, scope, off_topic, on_topic, margin=0.02)` measures the highest best-match cosine of the questions the index must not answer, the lowest of the ones it must, and suggests a cut-off just above the first; it reports when the groups overlap. `Searcher.best_cosine(query)` is the building block, and `SearchStats.best_cosine` and `.gated` show what the last search saw.

```python
class Query(BaseModel):
    scope: str
    text: str | None = None
    vector: list[float] | None = None
    seeds: int = 5                          # top-k concepts from the HNSW index
    hops: int = Field(1, le=2)              # bounded traversal
    fanout: int = 10                        # per hop: ORDER BY weight LIMIT fanout
    relation_types: list[str] | None = None
    facets: dict[str, list[Any]] = {}       # hard filter, e.g. from a route rule
    access_filter: list[str] | None = None  # labels the Reader cleared; applied to concepts before traversal
    resolve: bool = False                   # fetch live content through the Resolver
    now: datetime | None = None             # validity is checked against this; default: current time

class Hit(BaseModel):
    address: Address
    score: float
    path: list[str]                         # query -> concept id -> relation type -> address
    evidence_id: str                        # for precise citation
    context_path: list[str] = []            # the labels of the concept's context, top level first
    access_labels: list[str]
    resolution: Literal["confirmed", "moved", "unconfirmed"] | None = None
    content: str | None = None              # only when resolve=True and confirmed or moved
```

The Reader decides `access_filter`, and LadyGraph applies it without judging it. Concepts are filtered too, not only passages, because concept text is written from the sources.

Callers use the Python library directly. The CLI covers the operations that run outside a request: `ladygraph update`, `ladygraph export`, `ladygraph validate`. An MCP or HTTP interface will be added when a caller outside Python needs one.

## 9. Invariants the core enforces

| Core check | Invariant |
|---|---|
| Search serves only concepts with evidence that verifies | 1, 3 |
| Every relation and context stays inside one scope | 2 |
| Concept and context ids are permanent; context choices are pinned and replayed | 4 |
| A unit owns its evidence and relations only; a concept goes when its last evidence goes | 5 |
| Only **Valid** documents are indexed, and evidence carries `stale_after` | 6 |
| The ontology can require a `human:` actor for a relation type (e.g. `AMENDS`) | 7 |
| A glossary's document word becomes the title; human content wins on merge | 9 |
| User words lead only to document words, never into search terms | 10 |
| `hops <= 2`, `fanout` caps each hop, and no node is visited twice | 14 |
| Every `Hit` has a `path` and an `evidence_id` | 15 |
| No source text is stored: evidence is position and fingerprint only | — |

The remaining invariants (8, 11–13) depend on how the calling system uses LadyGraph:

- config applied at query time,
- filters as hard bounds,
- no change when disabled,
- results only added.

They are tested in each system's adapter, not in the core.

## 10. Implementation constraints

The implementation language is Python. Most of the time goes to LLM calls, embedding calls, Postgres and the LadybugDB engine. Measured on LadybugDB 0.21.2, embedded, 768-d vectors:

| Rule | Why |
|---|---|
| Write with Arrow tables and `COPY`, never row-by-row `CREATE` | 190,507 rows/s vs 223 rows/s |
| Pass vectors as Arrow `FixedSizeListArray` | Copying from a pandas column of numpy arrays fails ("Scanning of type numpy.ndarray has not been implemented") |
| Read results with `get_as_arrow()` | 15 ms vs 65 ms for 20,000 rows as Python tuples |
| Run each query as one Cypher statement (vector seed plus expansion) | Every extra round trip costs network latency over the Flight server |
| Use the native vector index; don't implement HNSW in Python | Building it took 14.3 s for 5,000 vectors; measure incremental insert against a full rebuild |
| Resolve evidence in batches (`WHERE chunk_id = ANY(...)`) | One round trip per search, not per hit |
| When the span has moved, hash each window of the passage | Passages are about 2,000 characters, so this is cheap. A true rolling hash would need a second, rollable fingerprint stored per span |
| Run LLM extraction with asyncio and a concurrency limit, on changed passages only | Extraction is network-bound and the slowest stage |

## 11. Repository layout

This layout is the original plan and is out of date. The current tree is in [README.md](../README.md), under "Folder structure".

```
ladyGraph/
  CONTEXT.md                        # glossary
  ladygraph/
    core/        address.py  model.py  ontology.py  registry.py  merge.py  pipeline.py
                 validate.py  validity.py  query.py  okf_io.py  normalize.py
    sources/     sql.py  json.py  skill.py  markdown.py
    resolvers/   pg.py  blueprint.py  file.py
    extractors/  llm_okf.py  declared.py  okf_bundle.py
    stores/      ladybug_embedded.py  ladybug_flight.py  cypher/
    cli.py
    schema/      ladygraph-v1.json  # generated from core/model.py; the public contract
  examples/
    minimal/     ladygraph.yaml  ontology.yaml  data/
```

`normalize.py` holds both normalizations under different names, so they can't be confused. `okf-validate` checks every exported bundle.
