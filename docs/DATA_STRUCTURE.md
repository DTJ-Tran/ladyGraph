# Index data structure

A technical description of the graph the index keeps, and of the records that feed it. It is domain-agnostic: it speaks of **domain knowledge**
(the documents, rules and entries an index is built from) and **contexts** (the topic tree that organises it), and names no deployment. Terms are
in [CONTEXT.md](../CONTEXT.md), the interfaces in [INTERFACE.md](INTERFACE.md), the configuration in [CONFIG.md](CONFIG.md), the rules the core
enforces in [invariant.md](invariant.md).

Where a section describes something that is designed but not built, it says so. Section 12 lists what is built and what is not.

## 1. What the structure is for

Search over domain knowledge needs three things at once:

1. **Granularity.** Answer at the right level, from a broad topic down to one fact.
2. **Hierarchy.** Keep a tree: a topic contains sub-topics, and a path explains where an answer sits.
3. **Typed links.** Facts relate to each other (a limit applies to a thing, a rule is an exception of another rule). A vector cannot express this.

So the index is three structures over one set of nodes: a **tree of contexts**, a **graph of concepts**, and a **vector per node**. Each answers a
different question and one search combines them. None of them holds source text: the index keeps *where* a fact is written, never the words.

## 2. The pipeline and the records it passes

```
 Source ──manifest──►  DocVersion per unit                  what changed? (cheap: hashes only)
 Source ──read──────►  Document { Passage, Passage, … }     the text, in memory only
                          │
                      Extractor  (reads a Document, places and links what it finds)
                          │
                       Contribution { Concept, Context, ContextChoice }     what one change unit adds
                          │
                       GraphStore.apply  (one transaction)
                          │
        ┌─────────────────┼───────────────────────┐
     Concept ─in─► Context        Concept ─SUPPORTED_BY─► Evidence      Concept ─RELATES─► Concept
     (tree: Context ─parent─► Context)   (position + fingerprint)        (typed, with evidence ids)
                          │
                       Searcher  ──►  Hit { address, score, path, evidence }
                          │
                       Resolver  (reads the live source to confirm the quote; the only reader of source text at search time)
```

| record | lives | holds |
|---|---|---|
| `Document`, `Passage`, `Declared` | memory, during extraction | the text; never written to the index |
| `Contribution` | memory, between extractor and store | what one change unit adds |
| `Concept`, `Context`, `Evidence`, `Relation` | the store | the index itself |
| `ContextChoice` (a *pin*), `DocVersion` | the store | what makes a rebuild repeat itself, and what makes an update cheap |

## 3. Identifiers, addresses and fingerprints

### 3.1 Addresses

An **address** is a validated string `<scheme>://<scope>/<locator>#<anchor>`. It is a string, not a class, because exchange formats require URI
strings and addresses are used as keys. The validator gives every address one canonical form (NFC, percent-encoding, lower-case scheme), so one
address always compares equal to itself.

| part | meaning |
|---|---|
| `scheme` | which source adapter owns the address (`doc`, `rule`, …: chosen in configuration) |
| `scope` | the partition of the index; a hard filter on everything. Concepts in one scope never point into another. |
| `locator` | the change unit: the smallest thing that is replaced as a whole |
| `anchor` | the position inside the unit: a passage, a field, a heading path |

A **document** has an address (`<document scheme>://<scope>/<unit>`) and each **passage** has one (`<scheme>://<scope>/<unit>#<anchor>`).

### 3.2 Ids

| id | form | derived from | stability |
|---|---|---|---|
| concept | `cpt_` + 12 hex | hash of scope, the context id and the *founding word* (matching-normalised) | permanent, opaque, never reused. A rebuild from the same pinned choices gives the same id. |
| context | `ctx_` + 12 hex | hash of scope, the parent id and the founding label | permanent. A rename changes the label, not the id. |
| evidence | a short key within its concept | assigned when the evidence is created | stable across rewrites; the footnote key `[^id]` in a body |

A concept's **path** (`/{scope}/{context path}/{slug}`) is the exported-bundle id. It changes when a concept moves; the id does not.

### 3.3 Normalisation and fingerprints

Three normal forms, each for one job:

| form | does | used for |
|---|---|---|
| `faithful` | NFC, whitespace collapsed to one space, trimmed. Keeps case, accents and punctuation. | the text that positions and fingerprints are computed in, and that a quote must match |
| `for_matching` | lower-case, accents and diacritics removed, non-alphanumerics to spaces | comparing words, deriving ids, matching a question to a declared word |
| `slug` | `for_matching` with hyphens | paths |

A **fingerprint** is a hash of a faithful span. `passage_fingerprint(raw)` hashes the whole faithful passage. Fingerprints let the index find a
span again after the source moves it, without storing the span.

## 4. Records that come from the source

### 4.1 Document and Passage

| `Document` field | meaning |
|---|---|
| `address`, `scope`, `unit` | where it is, which partition, which change unit |
| `shape` | how rows became a document: `assemble` (many rows → one), `decompose` (one file → several), `map` (one entry → one) |
| `version` | a `DocVersion` (below) |
| `title`, `metadata` | guides context choice: topics, group, type. Free keys. |
| `passages` | the ordered text; see below |
| `access_labels` | carried onto everything derived; **never enforced here**, only carried and filtered at search |
| `valid_from`, `valid_until` | the period the document is in force; evidence goes stale after `valid_until` |
| `declared` | an entry whose meaning a person declared in configuration, so no model is needed (see 4.2) |
| `rewrite`, `reading` | a flattened entry may be re-read once by a model; the reading is context for the extractor and **never evidence** |

A `Passage` is `address`, `text` (as written; in memory only), `fingerprint`, and `section` (a heading or path that guides context choice).

### 4.2 DocVersion: three hashes, three kinds of change

```
DocVersion { file, metadata, passages }
```

| hash | covers | a change means |
|---|---|---|
| `file` | the source's own version marker (a version number, a checksum) | the unit changed |
| `metadata` | every metadata field, access labels and validity | placement may change; text did not |
| `passages` | the ordered passage fingerprints | which passages changed can be computed |

Comparing the stored `DocVersion` with the source's manifest classifies each unit (new, changed, unchanged, removed) without reading any text.

### 4.3 Declared entries

A routing rule, a glossary term or a taxonomy already says what it is called and what people type for it. A `Declared` entry carries a `word`
(the name), `keywords` (the **user words**: aliases, synonyms, markers), and `facts` (other `label: value` lines). It becomes one concept with no
model call. Its passages still carry the text the evidence points at.

## 5. Records the index keeps

### 5.1 Concept

| field | meaning |
|---|---|
| `id`, `scope`, `path` | see 3.2 |
| `type` | one of the ontology's concept types |
| `context` | the **one** context it sits in |
| `title`, `description` | the name, and one sentence: the text that is embedded |
| `words` | `Word { text, kind: "document" \| "user", generated }`. A *document* word is what the text calls it; a *user* word is what people type, and leads to the document word, never the reverse |
| `evidence` | `Evidence` records (5.2): where it is written |
| `relations` | `Relation` records (5.3): typed links to other concepts |
| `body` | the index's own writing, citing `[^evidence-id]` |
| `generated`, `verified` | actor stamps: `human:<id>`, `process:<id>` or `<agent>/<version>`, with a time. The trust tier is derived: *unverified*, *machine* or *human* |
| `status` | `draft`, `stable`, `deprecated`; only `stable` concepts are served |
| `merged_into` | set on a redirect left by a merge |
| `embedding`, `embedding_model` | the vector of `"{title}. {description}"`, and the vector space it belongs to. A vector from another model is ignored at search. |
| `extra` | free keys, usable as search facets |

### 5.2 Evidence: a position and a fingerprint, never text

```
Evidence { id, resource, passage, start, length, fingerprint, unit, access_labels, stale_after }
```

| field | meaning |
|---|---|
| `resource` | the passage address |
| `passage` | the passage's fingerprint: **ownership is per passage** |
| `start`, `length` | characters, in the *faithful* passage |
| `fingerprint` | of the span at that position |
| `unit` | the change unit that contributed it |
| `access_labels`, `stale_after` | restamped from the document on every update |

The model forbids extra fields, so a quote cannot be stored by accident. Evidence is made by **locating a quote in code**: a model only supplies
the span it relied on, code finds it in the passage and computes the position. A quote that cannot be found is dropped, and a concept left with no
evidence does not exist.

At search time the `Resolver` reads the live source and returns `Resolution.status`: `confirmed` (found where recorded), `moved` (found elsewhere by
fingerprint, new position returned), `stale` (gone or changed), `unconfirmed` (timed out).

### 5.3 Relation

```
Relation { type, target, weight, evidence_ids, unit }
```

A typed edge from the concept that holds it to `target`, a concept id that **may not exist yet**. `type` is a relation of the ontology, which says
which concept types it may join, its cardinality and whether it may be created by a machine. `evidence_ids` point at evidence of the holding
concept. A relation without evidence is allowed only if it is structural (it came from the source's own data) and is re-sent with every update.

### 5.4 Context

| field | meaning |
|---|---|
| `id`, `scope` | see 3.2 |
| `parent` | the parent context, or `None` for the top level of the scope. Depth is open and differs between branches. |
| `label` | the editable name; a rename moves the exported directory, not the id |
| `description` | what the context holds; read by whoever places or routes into it |
| `metadata_seen` | metadata values of the documents placed here; used to boost candidates |
| `embedding`, `embedding_model` | as for concepts |
| `status` | `draft` (created by an extractor) or `stable` (accepted by a person) |
| `created_at` | ties between equal candidates break on the older context |

### 5.5 Pin (ContextChoice)

`ContextChoice { passage_fingerprint, metadata_version, word, context, generated }` records where a word of a passage was placed. A rebuild
**replays** it instead of asking a model again, so rebuilding gives the same index. A change to the document's metadata re-opens the choice.

### 5.6 Ontology

The ontology is configuration, not a record of the index: a set of **concept types** and **relation types** (each with allowed source and target
types, cardinality, and whether only a human may create it). It is checked in code when a contribution is applied. Changing it re-runs
validation, not extraction.

## 6. The tree and the graph

### 6.1 Concepts are equal, contexts are hierarchical

- A **concept** has no parent and no children. It sits in exactly one context (`Concept.context`).
- A **context** has a `parent`. Contexts form a tree.
- Links between concepts are typed relations from the ontology, **never tree edges**.

```
TREE (parent → child)                         GRAPH (typed relations, between concepts, may cross contexts)

Context A                                     c1 ── APPLIES_TO ──────► c3     A1 to A2
├── Context A1                                c2 ── EXCEPTION_OF ────► c5     A1 to B
│   ├── Concept c1                            c4 ── CONTAINS ────────► c1     A to A1
│   └── Concept c2
├── Context A2
│   └── Concept c3
└── Concept c4        (a concept may sit in a context that also has child contexts)

Context B
└── Concept c5
```

A relation never changes where a concept sits.

### 6.2 Containment between concepts is a relation

If concept A includes concept B the ontology holds `CONTAINS(A, B)` (one direction only, so a fact is stored once). It follows the same rules as any
relation: evidence is required and it is followed in both directions at search time.

| situation | expressed as |
|---|---|
| A and B belong to the same subject area | both are placed in one context |
| the text says A includes B | `CONTAINS(A, B)` with evidence |

### 6.3 Layers are depth

A node's level is its depth from the root, not its height above the leaves: height changes when another branch grows, depth is fixed once a context exists.

```
depth 1   broad contexts
depth 2   topics
depth n   the context that holds concepts
leaf      concepts: one fact each (level = context depth + 1)
```

Branches differ in depth, so "coarse" means "depth at most N", not "the top layer". The tree deepens only when a person decides or a quoted split
supports it.

### 6.4 Placing a concept

The extractor works down one level at a time: candidates are the children of the chosen parent (scope is the only hard filter); they are ranked by
vector similarity plus a boost when document metadata matches and a larger one when the section matches; the top 3 of each level are kept so a near
miss can still win below; a model then chooses one, or proposes a new draft context; the choice is pinned (5.5).

## 7. Ownership, versions and merging

**A change unit owns the evidence and relations it contributed, not the concepts.** Within a unit, ownership is per passage, so re-extracting two
changed passages leaves the evidence of the others alone. Applying a `Contribution` is four steps, in one transaction:

1. Remove the unit's evidence for the passages in `replaces` (all of them when `replaces` is `None`) and the relations that lose all evidence.
2. Restamp all of the unit's evidence, kept and new, with the contribution's `access_labels` and `stale_after`. A metadata change therefore reaches
   evidence whose text did not change.
3. Merge in the new concepts, creating the ones that do not exist.
4. Check each concept left with no evidence: if a human verified it, mark it `deprecated` and log it; otherwise delete it, leaving a redirect if it
   had been exported.

When two units give a concept different text, content from a human actor wins; otherwise the newest `generated.at` wins, and the vector travels with
the winning text. Merging two concepts keeps the older id; the other becomes a redirect.

## 8. Vectors and context summaries

| node | text embedded | vector |
|---|---|---|
| concept | `title + ". " + description` | `embed(text)`, stored with `embedding_model` |
| context | `description` (falls back to `label`) | `embed(description)` |

Vectors are **derived**: never exported, recomputed when the model changes, ignored at search when they come from another model. Cosines of different
node kinds are not comparable, so cosine is used only to choose entry points *within one depth*.

### 8.1 Context summaries: designed, not built

`Context.label` stays stable. `Context.description` is meant to become a summary that tracks the current members, rewritten by a model from the
descriptions of the concepts placed directly in it and the summaries of its child contexts. The design:

- the summary call never receives source text, so a summary does not touch evidence;
- each summary is rewritten from the current members only, never from the previous summary, so errors do not accumulate;
- a stored hash of the inputs (`summary_hash`) lets a rebuild with the same members reuse the stored text, keeping a rebuild repeatable;
- a change moves up the tree: new concept → its context → each ancestor, marked stale and refreshed bottom-up **outside** the write transaction;
- a context with very many members needs chunked summarising.

None of this exists in code: there is no `summary_hash` column and no refresh step. Today a context's `description` is written when the context is created.

A context is never a search answer. Only concepts carry evidence, so a context hit always resolves to concepts below it.

## 9. Storage

### 9.1 The store contract

`GraphStore` is a Protocol: `apply(contribution)` (atomic), `drop_unit`, `versions`, `pinned`, `known_types`, `registry`, `search`, `export`.
`InMemoryStore` is the reference implementation, `LadybugStore` (embedded graph database) and a networked variant implement the same contract, and
the same contract tests run against each.

### 9.2 Tables (the embedded graph database)

| table | key | holds |
|---|---|---|
| `Concept` | `id` | all concept fields; `embedding` as `DOUBLE[]` of any length; `words`, `verified`, `extra` as text |
| `Evidence` | `key` | `id`, `resource`, `passage`, `start`, `length`, `fingerprint`, `unit`, `access_labels`, `stale_after`. **A shared node**: two concepts that cite one quote share it. |
| `Relation` | `key` | `owner`, `seq`, `type`, `target`, `weight`, `evidence_ids`, `unit`. **The source of truth** for relations. |
| `Context` | `id` | `parent`, `label`, `description`, `metadata_seen`, `embedding`, `status`, `created_at` |
| `Pin` | `key` | a `ContextChoice` |
| `Version` | `key` | a unit's `DocVersion` (`file`, `metadata`, `passages`) |
| `Meta` | `key` | `schema_version`, `revision` |
| `SUPPORTED_BY` | Concept → Evidence | with `seq` |
| `RELATES` | Concept → Concept | `type`, `weight`, `unit`, `rid`. **Derived** from `Relation` rows. |

Depth and tree edges are not stored as tables: depth is derived from the `parent` chain, and a concept names its context in a column. Timestamps are
ISO text so the time zone survives.

### 9.3 Relations: the rows are the truth, the edges are derived

A relation is kept as a row in `Relation`, and a `RELATES` edge is kept for each row whose target exists. Why not edges alone (measured on the
embedded database, version 0.15.3):

- a relation may name a concept that does not exist yet: creating an edge to a missing node is accepted and creates nothing, with no error;
- rewriting a concept with `DETACH DELETE` removes every edge of the node, including edges other concepts own that point at it (11 edges became 0
  in the test while the rows still held every fact);
- the merge rules work on relation records: their unit, their evidence, and "remove when all evidence goes".

Why edges at all: a hop is cheaper and the graph can be viewed and queried by path. At 50,000 concepts a one-hop lookup took 34 ms from rows and
17 ms from edges, and two hops took 58 ms and 22 ms; at 5,000 they were equal.

Kept right by rebuilding, in the same transaction as any change, the edges of the changed concept and the edges that point at it from the rows. A
concept that arrives later picks up the relations that were waiting for it. `check_edges` says whether edges equal rows and `rebuild_edges` repairs
them, so edges are never the only copy. Opening a version 1 database (no edges) builds them from the rows.

Not tested: bulk loading edges with `COPY FROM` (a naive per-edge `UNWIND ... MATCH` took 370 s for 50,000 edges), a per-node neighbour cap inside
one query, and one table per relation type (one `RELATES` table with a `type` property is a design choice, because the ontology is configuration and a
table per type would need DDL on every ontology change).

### 9.4 Writing

A save is one explicit transaction, the version marker included, because a half-written save that moved the marker would never be repaired (the next
update trusts the marker). Measured on the embedded database: a statement sent without `BEGIN` commits alone; a failed statement aborts the
transaction; a process killed before `COMMIT` leaves nothing; only one write transaction runs at a time and a second is refused at once; one process
owns the database file. So the store takes a lock around each save, never carries on after an error, and routes every write through one helper that
exists only inside a transaction. Every text parameter passes through an escape rule, because the driver parses text that looks like a list or a map.

### 9.5 Export

The index can be exported as a bundle of markdown files, one per concept, in a folder per context:

```
bundle/
  index.md                      format version
  log.md                        created, deprecated, merged, moved
  ladygraph.manifest.json       format, scope, units → DocVersion, ontology fingerprint
  scope-a/
    index.md                    the top-level contexts
    topic-1/
      index.md
      concept-x.md              id in the front matter
      topic-1a/
        concept-x.md            a different concept: same word, different context
```

Typed relations are written twice (a `relations` front-matter key and plain links in the body). A moved concept or context leaves a stub at the old
path (`type: Redirect`).

## 10. Search over the structure

`Searcher` reads concepts and the context tree through a `ConceptSource` (any store). One search:

1. **Serve filter.** Keep only *servable* concepts: `stable`, not merged, with at least one evidence that is not stale and is allowed by the
   query's `access_filter`, at or above the required trust tier, and matching hard `facets` (type, context, or an `extra` key).
2. **Entry.** Take the best contexts at each depth, and the best concepts, by cosine, within one depth at a time.
3. **Route.** A model (the *decider*) judges which child context is probably the answer's, level by level, following a child only above `min_route`.
   Looking at every depth together, rather than strictly top-down, follows the "collapsed tree" idea of recursive summary trees (Sarthi et al.).
4. **Judge.** Concepts of the reached contexts are judged by the decider; a concept is returned only above `min_score`.
5. **Declared words.** A concept whose human-declared word appears in the question is returned with a fixed score, unless the decider scored it higher.
6. **Hop.** From the best concepts, follow typed relations in both directions, at most 2 hops and `fanout` per hop, with a visited set. A concept
   reached over one relation scores the seed's score times `decay` and its weight. A relation to a concept that is not served is not followed.
7. **Gate.** Optionally, if no concept is as close as `min_cosine`, the decider is not asked and only declared-word concepts are returned.
8. **Resolve.** Optionally read the live source to confirm each quote (5.2).

Each hit carries `address`, `score`, `path` (`query → concept → relation → … → concept`), `evidence_id`, `context_path` (the labels from the top
level down), `access_labels` and, when resolved, the resolution and content. A hit can therefore always say why it is there.

The tunable numbers are in `SearchConfig` (`per_depth`, `entry_concepts`, `beam`, `min_route`, `min_score`, `max_options`, `decay`,
`max_evidence`, `word_match`, `word_score`, `min_cosine`). Search reads every servable concept on each call; the vector column dominates that cost.

## 11. Invariants the structure keeps

Numbers refer to [invariant.md](invariant.md).

| invariant | how the structure keeps it |
|---|---|
| 1. Real text behind every result | Only concepts are returned and each needs evidence. A context hit resolves to concepts. A concept with no evidence is deleted. |
| 3. Exact quotes | Evidence is a located span with a fingerprint; the resolver verifies it against the live source at search time. |
| 4. A rebuild gives the same result | Ids derive from fixed founding fields; context choices are pinned and replayed. |
| 5. Removed sources leave no trace | A unit owns its evidence and relations; removing a unit removes them, and concepts left empty are deleted. |
| 7. A machine never creates "amends" links | Relations marked `requires_actor: human` are rejected from an automated extractor. |
| 14. Search does not wander | At most 2 hops, a fan-out cap, and a visited set. |

## 12. Status

| piece | state |
|---|---|
| Records: `Document`, `Passage`, `DocVersion`, `Concept`, `Evidence`, `Relation`, `Context`, `ContextChoice`, `Contribution` | built (`core/model.py`) |
| Context registry and candidate ranking (top 3 per level) | built (`core/registry.py`) |
| Apply and merge rules | built (`core/merge.py`; the store applies the same rules in a transaction) |
| In-memory store | built (`stores/memory.py`) |
| Embedded graph-database store, with edges derived from rows | built (`stores/ladybug.py`, `stores/plan.py`, `stores/reads.py`) |
| Networked graph-database store | built (`stores/ladybug_flight.py`) |
| Embedders (hosted, and a local one) | built (`embedding/`) |
| Searcher with the decider, relation hops and the relevance gate | built (`retrieval/searcher.py`) |
| Extractors | built (`extractors/`: model-read, declared, lexicon, reading, tagger-based) |
| Context summaries with a refresh step (8.1) | **not built** |
| A vector index (an exact scan is used) | **not built** |
| Bulk loading of edges for a very large rebuild (9.3) | **not built** |
| Moving relation hops into the database (hops are computed in Python from the loaded concepts) | **not built** |

## 13. Risks and open decisions

1. **Wrong placement at build time.** If a concept is placed under the wrong context, routing may never reach it. Entry at every depth gives a second
   route, but only if the node scores.
2. **Unequal depth.** Depth is open per branch, so "level 2" is not the same granularity everywhere.
3. **Summary quality.** A summary of weak descriptions is weak, and weak models produce weak words and few relations on real documents.
4. **Duplicate contexts.** The same topic under two labels splits its concepts. Draft contexts need a human merge.
5. **Decider consistency.** Scores across levels may not be calibrated; `min_route` and `min_score` are tuned values, not constants.
6. **Wide contexts.** Judging 50 children of one context is costly; `max_options` cuts by cosine.
7. **Cost and latency.** Each level costs a decider call; measure on your own question set before relying on an estimate.
8. **Open:** which embedder (it sets the vector size), which decider, and tuning of the search parameters on an evaluation question set.

## 14. Sources

- Malkov and Yashunin, HNSW, [arXiv 1603.09320](https://arxiv.org/abs/1603.09320). A node's layer is drawn at random, so those layers carry no meaning.
  The index's semantic depth is a different thing and the two must not be confused.
- Sarthi et al., RAPTOR, [arXiv 2401.18059](https://arxiv.org/abs/2401.18059). A recursive summary tree and the "collapsed tree" retrieval result.
  RAPTOR's nodes are summaries of document chunks, not concepts, so its numbers are a prior, not a promise.
- [LadybugDB vector extension](https://docs.ladybugdb.com/extensions/vector). HNSW index functions and filtered search through projected graphs.
