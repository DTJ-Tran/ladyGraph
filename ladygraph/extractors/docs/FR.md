1. Propose concepts. For each changed passage, find concepts and their words, using only ontology types.
2. Cite every concept. Give each concept at least one Evidence (address, start, length and fingerprint of a verbatim quote), and give each relation its evidence_ids.
3. Propose relations between concept. Relations must obey the ontology's cardinality caps, and AMENDS is never created, because only humans do that.
4. Place concepts in contexts. Pick among the top 3 candidates per level, or propose a draft context with a reason.
5. Be reproducible. Replay pinned choices, process only changed passages, and return a Contribution whose replaces is correct.

Concept (id = hash of scope + context + founding word)
 ├─ in 1 Context            (where it sits in the tree; changes on move, the id doesn't)
 ├─ N Words                 (document words and user words)
 ├─ N Evidence              (each is a quote span in one passage of one document)
 │     └─ each tagged with the unit (document) that contributed it
 └─ N Relations to other concepts
       └─ each backed by evidence_ids, or structural (e.g. PART_OF)

