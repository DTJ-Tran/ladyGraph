# LadyGraph

A concept index over knowledge that lives in other systems. It records concepts, how they relate, and where each one is grounded, without holding the knowledge itself.

## Language

### Ingestion

**Source**:
A system LadyGraph reads from (a database table, a config store, a folder of files), configured with exactly one **Shape**.
_Avoid_: Connector, input

**Resolver**:
Looks up, at search time, what an address points to now, and confirms its **Evidence**. It is separate from the **Source**: a **Source** feeds the index in batches, while a **Resolver** serves search requests, many addresses at once. When it can't answer in time, the hit is still returned, marked unconfirmed. It is never asked about a **Document** the **Reader** has not cleared.

**Document**:
The only form in which knowledge reaches the **Extractor**: a whole, addressable unit of text plus its metadata. A database passage, a config section and a **Skill** each arrive inside a **Document**. A row with no **Document** is not knowledge.
_Avoid_: Record, row, fragment

**Valid**:
A **Document** that is in force: published, active, and within its validity period. Only **Valid** **Documents** are indexed, searched and referenced. A **Document** stops being **Valid** when it expires, is archived, withdrawn or deleted, or is fully replaced by another **Valid** **Document**. It then leaves the index, taking with it every **Concept** it alone supported. A **Document** that is only amended stays **Valid**. Unlike an **Access label**, being **Valid** decides what exists in the index, not who may see it.

**Validity period**:
From a **Document**'s effective date up to, but not including, the earlier of its expiry date and the effective date of a **Document** that replaces it, in the system time zone. Without an effective date it starts at publication; without an end it lasts until replaced or archived. A **Document** waiting to take effect is not yet **Valid** and is not indexed. The end works as a timeout: once it passes, the **Document** stops counting at that instant, before any cleanup runs.
_Avoid_: In use, live, current

**Access label**:
Metadata on a **Document** saying who may read it, such as a confidentiality level. LadyGraph carries it on every **Document** and onto everything derived from it, but never enforces it. Every **Document** is indexed whatever its label.
_Avoid_: Permission, security level (implies LadyGraph enforces it)

**Reader**:
The system that queries LadyGraph on behalf of an end user, and decides from **Access labels** what that user may see.
_Avoid_: Consumer, client

**Fingerprint**:
A hash standing in for a piece of source text. LadyGraph keeps **Fingerprints**, addresses and **Concepts**, never the source text itself.

**Evidence**:
What shows a **Concept** is grounded: an address, plus where the supporting words sit in that passage (start and length) and their **Fingerprint**. Positions and **Fingerprints** are taken on the passage as written, only normalized faithfully (Unicode NFC, runs of whitespace collapsed). Case, diacritics, punctuation, digits and symbols are kept, because "résumé"/"resume", "70%"/"70" and "≤"/"≥" are different rules. The lossy normalization used for matching **User words** is never used for **Evidence**. It is confirmed by hashing at that position, or anywhere in the passage if the words moved. If the words are found nowhere, the **Evidence** is stale.
_Avoid_: Quote (a quote is source text, which LadyGraph never keeps)

**Document version**:
A **Document**'s version, made from three parts: its file version, its metadata version, and its passages version (built from each passage's **Fingerprint**). Comparing the parts shows what changed, so only that is redone: new metadata re-opens **Context** choices, and changed passages are re-extracted while unchanged ones keep their pinned choices. A **Document** still being processed has no version yet and is skipped.

**Change unit**:
The part of a **Source** that changes and is replaced as a whole: one document, one config section, one skill.
_Avoid_: Group (reserved for clustering), batch

**Shape**:
How a **Source**'s items become **Documents**: **Assemble**, **Decompose** or **Map**.

**Assemble**:
The **Shape** where many source items form one **Document**, such as a document's passages plus its metadata.

**Decompose**:
The **Shape** where one source item yields many **Documents**, such as a long knowledge file yielding one per section.

**Map**:
The **Shape** where a source item adds no content to mine; its meaning is the existing concepts or tasks it is bound to. Human config and skills are mapped.

**User word**:
A word or phrase an end user types that the **Documents** don't use, such as "laptop" or "car pool".
_Avoid_: Alias (ambiguous about direction)

**Document word**:
The word the **Documents** actually use for the same thing, such as "notebok computer" (as OCR'd) or "carpool scheme".
_Avoid_: Term (ambiguous), canonical name

**Glossary entry**:
A human-declared mapping from one or more **User words** to one **Document word**, optionally with a note. It is **Mapped**, one entry per **Change unit**, and the mapping runs one way only: user to document. It never creates a **Concept**; it adds its **User words** to the **Concept** that holds its **Document word**.

**Skill**:
A whole instruction that is useful only in a context: when answering about certain concepts, or when doing a task that needs certain domain knowledge. Never decomposed. It arrives as one **Document**, and its "use when" text is the evidence for what it **Serves**.

**Serves**:
The link from a **Skill** to a concept or task it applies to, grounded in a quote from the **Skill**'s own "use when" text.

### Flagged ambiguities

- "Group" was used for both the unit of change and similarity clustering. Resolved: the unit of change is a **Change unit**; **Group** means clustering only.
- **Context** could have come from document metadata, the section, or the **Extractor**. Resolved: the **Extractor** decides, with metadata and section as guidance.
- Drafts could have been indexed with a label, like confidentiality. Resolved: an **Access label** says who may read true knowledge; a draft isn't confirmed knowledge yet, so only **Valid** **Documents** are indexed.
- Same word in different domains (HR vs Financing) was raised as a collision risk. Resolved: domains are separate scopes, so they never compete. Ambiguity exists only between siblings at one **Level**.

### Indexing

**Concept**:
One meaning of a word in a **Context**, grounded in at least one **Document**. It holds every word for that meaning: the **Document words** found in **Documents** and the **User words** added by **Glossary entries**. The same word in two **Contexts** is two **Concepts**: "Apex" in a travel-expense policy is not "Apex" in a car-loan policy.
_Avoid_: Term, entity, node

**Concept id**:
A **Concept**'s permanent identity, opaque and never reused. Everything inside LadyGraph refers to a **Concept** by it. A **Concept** also has a readable path (its OKF id), which changes when its **Context** is renamed or split.
_Avoid_: Path (the path is where it is now, not who it is)

**Redirect**:
What a **Concept** or **Context** leaves at its old path when it moves, pointing to the new path, so old links still lead somewhere.

**Context**:
The setting that gives a word its meaning. Two occurrences of a word belong to the same **Concept** only if they share a **Context**. The **Extractor** decides each occurrence's **Context**, guided by its **Document**'s metadata (topics, document group, document type) and by the section the occurrence sits in.

**Level**:
A layer of the concept hierarchy, coarse at the top and finer below. The top is the scope (a domain), which is never crossed. Every candidate at a **Level** shares a parent. A word is placed by settling its meaning one **Level** at a time, choosing among siblings only, so ambiguity is always between siblings. Depth is open, as in an OKF bundle: a domain is the bundle root, a **Context** is a directory that may hold child **Contexts**, and a **Concept** is a file in its **Context**'s directory.

**Context registry**:
The list of **Contexts** known in a scope. Each **Context** has a permanent opaque id, a label and a description that people may edit, and the metadata its occurrences came from. When the **Extractor** places an occurrence, candidates are narrowed by metadata and ranked by meaning. The **Extractor** reuses one if it fits, and creates a new draft **Context** only if none does. The choice is pinned, so a rebuild repeats it.
_Avoid_: Topic list, taxonomy (those are human config that only guides it)

**Group**:
A cluster of similar concepts formed during indexing, such as credit-limit knowledge drawn from several skills and documents.
_Avoid_: using it for a **Change unit**

## Example dialogue

> **Dev:** When a skill file changes, do we re-index its sections?

> **Domain expert:** A skill has no sections to us. It's one **Change unit**, and it's **Mapped**: what matters is which concepts it's bound to.

> **Dev:** And documents?

> **Domain expert:** Documents are **Assembled** from their passages. If the document changes, that whole **Change unit** is replaced.

> **Dev:** So "group" never means a document?

> **Domain expert:** Right. A **Group** is a cluster of similar concepts. It can span many documents and skills.
