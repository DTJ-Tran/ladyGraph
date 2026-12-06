"""
Lesson 1c: the ontology (core/ontology.py): which types and relations are allowed, and who may assert them.

DATA CONTEXT: no policy text here, only a tiny schema written in YAML.
  types:     term, article, document  (the kinds of things in the policy graph)
  relations: DEFINES (article -> term), AMENDS (human only), PART_OF (article -> one document)
You then test four edges against it: allowed, wrong direction, wrong actor, and undeclared.
"""
from ladygraph.core.ontology import Ontology

o = Ontology.from_yaml("""
types:
  term:    {description: A word with business meaning}
  article: {description: A clause}
  document: {description: A policy document}
relations:
  DEFINES: {description: A passage gives the meaning of a term, from: [article], to: [term] }
  AMENDS:  {description: One document changes another, from: [article], requires_actor: human} 
  PART_OF: {from: [article], to: [document], max_targets: 1,  limit_hint: An article belongs to exactly one document}
""")

# requires_actor: human -> not displayed in extractor_brief

o.check_relation("DEFINES", "article", "term", "extractor/v1")  # OK
o.check_relation("DEFINES", "term", "term", "extractor/v1")     # VIOLATION: cannot start at term
o.check_relation("AMENDS", "article", None, "extractor/v1")     # VIOLATION: requires a human: actor
o.check_relation("CITES", "article", "term", "extractor/v1")    # UNDECLARED: kept as an untyped link

# print(o.extractor_brief())
