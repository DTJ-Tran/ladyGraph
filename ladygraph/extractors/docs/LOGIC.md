# Extractor logic (draft)

Status: draft for discussion. Nothing here is implemented yet, and `extractors/` is empty.
Terms are defined in [CONTEXT.md](../../CONTEXT.md). Interfaces are in
[INTERFACE.md](../../docs/INTERFACE.md) §6, and invariant numbers refer to
[invariant.md](../../docs/invariant.md).

## 1. Purpose

The extractor turns one changed Document into one `Contribution`. The contribution holds the concepts,
the relations between them, the evidence that supports them, and the contexts they sit in. The extractor
never stores source text and never touches the store. `run_update` validates and applies what it returns.

```python
extract(doc, changed, ontology, registry, pinned, context_only) -> Contribution
```

## 2. What the caller has already decided

`run_update` (core/pipeline.py) runs `classify` and `changed_passages` before it calls the extractor.

| Input | Meaning |
|---|---|
| `doc` | A `Document` assembled by the Source. The extractor reads the passages and never changes them. |
| `changed` | Fingerprints of the passages to work on. The extractor leaves every other passage alone. |
| `context_only` | The text did not change, only the metadata. Re-choose contexts and do not re-extract. |
| `pinned` | Earlier `ContextChoice`s for this unit. The extractor replays them and does not ask again. |
| `registry`, `ontology` | The context tree, and the allowed types and relations. |

The extractor must set `Contribution.replaces` to exactly what `contribution_scope` expects. Otherwise
`run_update` stops the update, because a mismatch means the extractor has a bug.

## 3. Functional requirements

1. **Extract concepts.** For each changed passage, find words, a one-sentence description and a type from the ontology.
2. **Ground every concept in evidence.** A verbatim quote becomes `Evidence` (address, start, length,
   fingerprint), never text. Each relation lists the `evidence_ids` that support it (invariants 1 and 3).
3. **Place concepts in contexts.** Pick among the top 3 per level, or propose a draft context with a reason.
4. **Relate concepts.** Use typed relations from the ontology, within the cardinality caps. Never create `AMENDS` (invariant 7).
5. **Be reproducible.** Replay pinned choices, call the LLM only for changed passages, and return the
   right `replaces` (invariant 4).

## 4. Flow

```
doc, changed, pinned
  │
  ├─ context_only? ──yes──► [C] place only (skip A and B) ──► [E] assemble
  │
  ▼
[A] render   the whole assembled document as one labelled text, with the `changed` passages marked
  │
  ▼
[B] extract  (LLM call 1, once per document)
  │   in:  the full document, the document metadata, ontology.extractor_brief(),
  │        the `changed` marks, and the concept ids and types already in the scope (store.known_types)
  │   out: candidates = [{passage, word, type, description, quote}]
  │        relations  = [{source, type, target, passage, quote}]
  ▼
[G] ground   (code)   turn each quote into Evidence inside the cited passage; drop what cannot be located
  │
  ▼
[C] place    (code + LLM call 2)   one level at a time
  │   a pinned choice for (passage fingerprint, metadata version) exists? use it, no LLM call
  │   otherwise rank() gives the top 3, and the LLM chooses one or proposes a draft context
  ▼
[E] assemble (code)   concepts, relations, contexts, new ContextChoices, replaces, access_labels, stale_after
  │
  ▼
Contribution, then run_update: validate_contribution and store.apply
```

Steps A, G and E are plain code, and so is the ranking inside C. Only B and the choice in C call an
LLM. Each call uses a typed schema (structured output) and temperature 0.

## 5. Steps

### [A] Render the document

The extractor feeds the full assembled document to the model, so the model reads each passage in the
context of the others. The Source already assembled it (`doc.passages`, in order).

```
<document address="pgdoc://finance/D1" title="..." >
  metadata: topics=..., group=..., doc_type=...
  <passage address="pg://finance/D1#Điều 5" section="Chương II > Điều 5" extract="yes">
    ...text as written...
  </passage>
  <passage address="pg://finance/D1#Điều 6" section="Chương II > Điều 6" extract="no">
    ...
  </passage>
</document>
```

- The extractor sets `extract="yes"` on the passages in `changed`. The others are context only.
- On `add`, every passage is `yes`.
- On `file` and `passages`, unchanged passages stay `no`, because they keep their evidence and pinned choices.
- The document part of the prompt comes first and is identical between calls for the same version,
  so the provider can cache it.

### [B] Extract concepts and relations

This is one LLM call per document. The prompt is built from `ontology.extractor_brief()` (types,
declared relations, cardinality text). The model reads the whole document and returns results only
for passages marked `yes`:

```
candidates: { passage: address, word: str, type: str, description: str, quote: str }
relations:  { source: concept ref, type: str, target: concept ref, passage: address, quote: str }
```

- The `quote` is copied from the cited passage. The extractor discards a candidate or relation
  without one and does not try to repair it.
- A relation's source or target may be a concept in another passage of this document, which is the
  benefit of reading everything. It may also be a concept already in the scope.
- A target may not exist yet. `validate_contribution` then warns, and the relation stays unresolved.
- `AMENDS` and any type with `requires_actor: human` is not in the brief, and the extractor drops it
  if the model proposes it anyway.
- Structural relations from the database (for example `PART_OF`) carry no evidence. The extractor
  re-sends them with every contribution.

### [G] Ground

The extractor locates each candidate's and relation's `quote` in the passage it cites. It uses
`locate()` against the faithfully normalized text (`core/normalize.py`). On success the quote becomes:

```
Evidence(id, resource=passage.address, passage=passage.fingerprint,
         start, length, fingerprint, unit=doc.unit, access_labels=doc.access_labels,
         stale_after=doc.valid_until)
```

- If the quote is not in the cited passage, even if it exists elsewhere in the document, or appears
  more than once without a unique match, the extractor drops the candidate or relation and logs why.
  A relation's `evidence_ids` come from its grounded quote.
- If the model cites a passage marked `extract="no"`, the extractor ignores the citation. Unchanged
  passages never gain new evidence.
- `validate_contribution` does not re-check the quote against the text. It checks unit ownership,
  types, cardinality and user-word actors. So this step is the only place that enforces invariant 3
  on the way in. The Resolver checks it again at search time.

### [C] Place in a context

For each candidate, the extractor works down from the domain root one level at a time:

1. Look for a pinned `ContextChoice` with this passage fingerprint and the current metadata version.
   If one exists, use its context and make no LLM call.
2. `registry.rank(parents, vector, metadata, section)` returns the top 3 children. Only scope is a hard filter.
3. LLM call 2 picks one, or proposes a new draft `Context` and gives a reason. It reads the
   candidates' descriptions.
4. Repeat below the chosen context until it has no children, or the model stops.
5. Record a new `ContextChoice(passage_fingerprint, metadata_version, word, context, generated)`.

The tree never deepens on its own. A new context is always `draft`, and only an admin promotes it.
The concept id comes from the scope, the context id and the founding word (`concept_id`), so the
choice fixes the id.

### [E] Assemble

- Merge candidates that share a concept id (same context and word) into one `Concept`, with all their evidence.
- Set `generated = Actorstamp(by="<producer>/<version>", at=now)`. The status is `stable` with
  evidence and `draft` without.
- Set `Contribution.replaces`, `access_labels` and `stale_after` from `contribution_scope(doc, replaces)`.
- Return the new contexts and the new pinned choices with the contribution.

## 6. Failure behaviour

| Situation | Behaviour |
|---|---|
| LLM call fails or times out | Retry with backoff. If it still fails, raise. The scheduler records the error and retries after the poll interval. The extractor never returns a partial contribution. |
| Output does not match the schema | Retry once with the validation error, then drop that passage and log it. |
| Quote not found in the passage | Drop that candidate or relation. |
| Unknown type | Keep it as a generic type. `validate_contribution` warns. |
| `replaces` mismatch | Cannot happen if [E] uses `contribution_scope`. If it does, `run_update` raises. |

## 7. Determinism and cost

- Use temperature 0 and a fixed prompt version, and record the model name in `generated.by`.
- A rebuild from the same pinned choices gives the same ids. The model reads the whole document but
  may extract only from the `changed` passages, so everything else replays from pins and kept evidence.
- Every update of a document pays for reading all of it once. The document part of the prompt comes
  first and stays the same for a version, so the provider can cache it. A document too long for the
  context window needs a fallback (see open question 1).
- Concurrency is an `asyncio.Semaphore` across documents. Within a document there is one call for B,
  then the context choices in C. The caller stays synchronous, as in the `Extractor` protocol.

## 8. Seams for testing and swapping

```python
class LlmClient(Protocol):
    def complete(self, prompt: str, schema: type[BaseModel]) -> BaseModel: ...
```

- The extractor depends only on `LlmClient`. ADK, a raw SDK or a fake can sit behind it.
- Tests use a fake client that returns canned candidates. They assert on the `Contribution` and on
  what `validate_contribution` reports.

## 9. Open questions

1. What happens when a document does not fit the context window? One option is to split by top-level
   section and send each section with the document outline. The other is to fail loudly. Either way
   we need the real length of the longest EXB documents.
2. Concepts and relations come from one call now. Is that reliable enough, or does a long document
   need a second pass over the candidates for relations only?
3. How should the extractor pick a quote that appears twice in a passage? It could take the first
   occurrence, or ask the model for an offset.
4. Where does the embedding for `rank()` come from, the passage text or the candidate's description?
5. Does `context_only` need the LLM at all when the pinned context still exists?

## 10. Implementation notes (`extractors/llm_okf.py`)

The first implementation differs from the draft above in these ways.

1. **The model does not name passages.** The model returns a quote only. The extractor searches the quote in the changed passages (first match wins) and takes `start` and `length` from that search. A quote found only in an unchanged passage is dropped.
2. **`replaces` comes from `replaces_for`** in `core/pipeline.py`. The extractor receives `changed` but not the update action, and `replaces_for` applies the same rule as `changed_passages`. A test checks that the two agree for every action.
3. **`context_only` still calls the LLM.** Replacing a passage's evidence means sending it again, and a pinned choice stores no quote. The reopened passages are re-extracted, and only they.
4. **Type and cardinality rules are enforced in the extractor.** A relation with the wrong types or direction, or one over its cap, is dropped. Otherwise `validate_contribution` rejects the whole document for one bad relation.
5. **The schema is built from the ontology** (`core.concept.extraction_schema`). Concept and relation types are enums, so the server cannot return an undeclared type, and relations that need a human are never offered. `word` is capped at 60 characters, enforced by the server.
6. **Strict schemas make every key required.** ADK sends `strict: true`, so the prompt example must show every key, including `"relations": []`. Without that the model tried to close the object, the grammar refused, and it emitted newlines until the token limit.
7. **Context placement** is one LLM call per concept per level, with a private copy of the registry so new draft contexts do not leak if the contribution is rejected. Pinned choices are stored per (passage, word) and are re-sent with every contribution that replaces their passage.
8. **The sync `complete()` reuses one event loop**, which also removes the LiteLLM "never awaited" warning.

Known weaknesses on real text (Gemma E4B): words are often clauses or bare figures, and a 60-character cut can stop in the middle of a word. Relations are rare. Placement costs one call per concept, so a batched placement call is the obvious next saving.
