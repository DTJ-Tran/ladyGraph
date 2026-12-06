"""
Lesson 1g: queries and hits (core/query.py), plus a pointer to the update loop (pipeline).

DATA CONTEXT: a staff question, "tiền tiếp khách tối đa bao nhiêu?" (how much at most for client entertainment?).
  Query -> scope "finance", reader cleared for "internal"
  Hit   -> the Concept, then Điều 5, then the quote "tối đa ≤ 70% so với dự toán" fetched from the passage
No store exists yet, so you build both the question and the answer by hand to see their shape.
"""
from ladygraph.core.query import Query, Hit

from sample_data import art5, concept, evidence

# A staff member asks "tiền tiếp khách tối đa bao nhiêu?". The Query says where and how far to search;
# the GraphStore (not written yet) answers it with Hits. Here we only build both sides.
q = Query(scope="finance",                           # never crosses domains
          text="tiền tiếp khách tối đa bao nhiêu",
          seeds=5, hops=1, fanout=10,                # top-5 concepts, then one hop, at most 10 per hop
          relation_types=["DEFINES"],                # None = every traversable relation
          access_filter=["internal"],                # labels this reader is cleared for
          resolve=True)                              # also fetch the live quote through the Resolver
print(q.hops, q.relation_types, q.now)               # now=None: the store uses the current time

hit = Hit(address=art5.address, score=0.92,
          path=[concept.id, "DEFINES", art5.address],   # query -> concept -> relation -> address
          evidence_id=evidence.id, access_labels=["internal"],
          resolution="confirmed", content=art5.text[evidence.start:evidence.start + evidence.length])
print(hit.resolution, "|", hit.content)              # tối đa ≤ 70% so với dự toán

# hops is capped at 2; anything larger is rejected.
try:
    Query(scope="finance", hops=3)
except ValueError as err:
    print("rejected:", err.errors()[0]["msg"])

# pipeline.py: the update loop is not shown yet.
