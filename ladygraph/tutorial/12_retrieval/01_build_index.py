"""STEP 1 OF 2. Build the index from real finance documents.

    bash tutorial/12_retrieval/run.sh build                                    # Gemma on Modal + EmbeddingGemma here
    bash tutorial/12_retrieval/run.sh build --llm vertex --embedder vertex      # Gemini and Google embeddings
    bash tutorial/12_retrieval/run.sh build --server grpc://host:50051 --token <write token>   # save on a server

What this teaches: how documents become an index. Read the numbered sections top to bottom. The output tells you what
happened at each step. It takes a few minutes, because an LLM reads every document. The index is written into a
DATABASE (LadybugDB, a graph database that is one `.lbdb` file on disk) as the build goes. Every build gets its own folder,
`.cache/builds/<date-time>/`, so builds are kept and can be compared, and `.cache/builds/LATEST` names the newest one
for step 2 (`02_search.py`).

With `--server` the index is saved on a Ladybug Flight server instead of a local file (our build of
`ladybug-flight-server`, which has the `transaction` action; start it with `--write-token <token>`). Each document is still saved
as one transaction. The server keeps the index between runs, so running this again is an UPDATE: documents that did not
change are skipped, and only changed ones cost LLM calls. Step 2 then searches it with `search --server <address>`.

The idea in one picture:

    documents (Postgres)                         THE INDEX (nothing here is source text)
    ┌──────────────────┐   LLM reads, finds     ┌─────────────────────────────────────────────┐
    │ passage 1        │   concepts + quotes    │ Context tree      Chi phí > Tiếp khách      │
    │ passage 2        │ ─────────────────────► │ Concept           "hạn mức tiếp khách"      │
    │ ...              │                        │   Evidence        pg://finance/doc#anchor   │
    └──────────────────┘                        │                   start=120 length=48       │
                                                │                   fingerprint=ab12...       │
                                                └─────────────────────────────────────────────┘

  * A CONCEPT is something a staff member could search for ("hạn mức tiếp khách", "Tổng Giám đốc").
  * EVIDENCE is the proof: which passage, where in it, and a fingerprint of the exact words. The index keeps the
    pointer and the fingerprint and never the words, so the documents stay the only copy of the text.
  * A CONTEXT is a topic folder. Concepts sit in contexts, and contexts nest: this is the tree that search walks.
  * The DATABASE keeps all of it on disk. One document is saved as ONE transaction: either everything about that
    document is in the database, or none of it is, even if the process is killed half way. Section 8 shows this.

Needs: PG_DB_URL (the Postgres). For `--server`, a running server and its write token (`--token`, or the environment variable
LADYGRAPH_WRITE_TOKEN). Then, depending on the options: the Gemma endpoint on Modal and the EmbeddingGemma
file on this machine (the defaults), or a Google login with access to the Vertex AI project (`--llm vertex`,
`--embedder vertex`; run `gcloud auth application-default login` once).
"""
import argparse
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from ladygraph.core.ontology import Ontology                                  # noqa: E402
from ladygraph.core.pipeline import run_update                                # noqa: E402
from ladygraph.core.validity import DEFAULT_TZ                                # noqa: E402
from envcheck import require_env                                      # noqa: E402
from ladygraph.embedding import LiteRtEmbedder, VertexEmbedder, VertexEmbeddingConfig   # noqa: E402
from ladygraph.extractors.llm_okf import LlmOkfExtractor                      # noqa: E402
from ladygraph.llm import LlmConfig                                           # noqa: E402
from ladygraph.llm.adk import create_client                                   # noqa: E402
from ladygraph.sources.resolver import SourceResolver                         # noqa: E402
from ladygraph.sources.sql import SqlSource, SqlSourceConfig                  # noqa: E402
from ladygraph.stores.index import open_index                                 # noqa: E402
from ladygraph.stores.ladybug import LadybugStore                              # noqa: E402

# ----------------------------------------------------------------------------------------------- settings
SCOPE = "finance"                                                   # which domain of the database to index
EMBEDDING_MODEL = Path(os.environ.get("EMBEDDING_MODEL_PATH") or ROOT.parent / "embedding_model/embeddinggemma-2-text-270m.litertlm")
SOURCE_CONFIG = ROOT / "tutorial/08_extractors/sql_source.yaml"     # how to read the database (tables, queries, mapping)
ONTOLOGY_FILE = ROOT / "tutorial/08_extractors/ontology.yaml"        # which concept types and relations are allowed
VERTEX_LLM = ("gemini-3.8-flash", "global")                         # (model, region) for the extractor
VERTEX_EMBEDDER = ("gemini-embedding-001", "us-central1")           # (model, region); each model works only in some regions
CACHE = HERE / ".cache"
BUILDS = CACHE / "builds"                                           # one folder per build, holding its database file
# Four short documents that answer the demo questions in step 2. (The whole scope is 24 documents, two of them over
# 50,000 characters; they would work too, but take much longer.) Matched by the start of the title.
TITLES = ("101 EXAMPLE ISSUE EXPENSE LIMITS", "101_APX05_CLIENT ENTERTAINMENT LIMITS", "101_APX02_ADVANCE LIMIT RULES",
          "56 EXAMPLE ISSUE APPROVAL TIERS")


def section(title: str) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def need_model() -> None:
    """Stop early, before anything slow, when the local embedding model file is missing."""
    if not EMBEDDING_MODEL.is_file():
        print(f"embedding model not found at {EMBEDDING_MODEL}; set EMBEDDING_MODEL_PATH to override", file=sys.stderr)
        raise SystemExit(2)


parser = argparse.ArgumentParser()
parser.add_argument("--llm", choices=["gemma", "vertex"], default="gemma", help="gemma: Gemma on Modal | vertex: Gemini on Vertex AI")
parser.add_argument("--embedder", choices=["litert", "vertex"], default="litert",
                    help="litert: EmbeddingGemma on this machine | vertex: a Google embedding model")
parser.add_argument("--server", help="save the index on a Ladybug Flight server, e.g. grpc://localhost:50051, instead of a local file")
parser.add_argument("--token", default=os.environ.get("LADYGRAPH_WRITE_TOKEN"),
                    help="the server's write token (default: the environment variable LADYGRAPH_WRITE_TOKEN)")
args = parser.parse_args()
if args.embedder == "litert":
    need_model()                                                    # fail fast, before the slow steps
login = {"authorization": f"Bearer {args.token}"} if args.token else None     # how this script proves it may write to the server


# Settings that come from the environment (see .env.example and the README). Each check stops here, before any network call.
require_env("PG_DB_URL", "the Postgres URL of the document database, e.g. postgresql+psycopg://user:password@host:5432/dbname")
if args.llm == "gemma":
    GEMMA_URL = require_env("GEMMA_URL", "the base URL of your Gemma endpoint")
if args.llm == "vertex" or args.embedder == "vertex":
    VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")

# -------------------------------------------------------------------------------------- 1. the SOURCE
section("1. SOURCE: where the documents come from")
# A Source reads documents out of some system and hands them over as `Document` objects: a title, some metadata
# (document type, confidentiality, validity dates) and a list of passages. SqlSource is configured by a YAML file
# that says which tables and queries to use. The index core never sees SQL.
source = SqlSource(SqlSourceConfig.model_validate(yaml.safe_load(open(SOURCE_CONFIG))["sources"][0]))
now = datetime.now(DEFAULT_TZ)
valid = source.manifest(SCOPE, now)                                 # only documents that are valid at `now`
print(f"documents valid in scope '{SCOPE}': {len(valid)}")

chosen = {unit for unit in valid if source.read(SCOPE, unit).title.startswith(TITLES)}
for unit in sorted(chosen):
    doc = source.read(SCOPE, unit)
    print(f"  {doc.title[:62]:62} {len(doc.passages):3d} passages  labels={doc.access_labels}")


class OnlyThese:
    """The same Source, limited to the chosen documents."""
    scheme, shape = source.scheme, source.shape

    def manifest(self, scope, at): return {u: v for u, v in source.manifest(scope, at).items() if u in chosen}
    def read(self, scope, unit): return source.read(scope, unit)
    def next_boundary(self, scope, at): return None


# ------------------------------------------------------------------------------------ 2. the ONTOLOGY
section("2. ONTOLOGY: what the extractor may produce")
# The ontology is the schema for knowledge. It lists the concept types (limit, rule, procedure, body, ...) and the
# relations allowed between them (APPLIES_TO, APPROVED_BY, ...), each with the types it may connect. The LLM is
# forced to use these names, so the index never fills up with invented types.
ontology = Ontology.load(ONTOLOGY_FILE)
print("concept types:", ", ".join(ontology.types))
print("relations    :", ", ".join(ontology.relations))

# ---------------------------------------------------------------------------------------- 3. the LLM
section("3. LLM and EMBEDDER: the two models the extractor uses")
# The LLM reads a whole document and answers in a fixed JSON shape: concepts, each with a word, a type, a one-sentence
# description and an exact QUOTE from the text. It also chooses which context each concept belongs in.
if args.llm == "gemma":
    requests.get(GEMMA_URL + "/health", timeout=300)                # wakes the Modal server if it was asleep
    llm = create_client(LlmConfig(backend="litellm", model="google/gemma-4-E4B-it", api_base=GEMMA_URL + "/v1",
                                  temperature=0.0, timeout_s=300, attempts=2, max_output_tokens=4096))
else:                                                               # Gemini on Vertex AI, signed in as you (see the top of this file)
    llm = create_client(LlmConfig(backend="gemini", model=VERTEX_LLM[0], project=VERTEX_PROJECT, location=VERTEX_LLM[1],
                                  temperature=0.0, timeout_s=300, attempts=2, max_output_tokens=4096))
# The embedder turns text into a vector of numbers so that similar meanings are close together. The extractor uses it
# to rank which existing contexts a new concept is closest to, and stores a vector on every concept and context.
CACHE.mkdir(exist_ok=True)
if args.embedder == "litert":
    embedder = LiteRtEmbedder(EMBEDDING_MODEL, cache_dir=CACHE)     # runs on this machine, no network
else:                                                               # a Google model; 768 numbers keeps vectors small
    embedder = VertexEmbedder(VertexEmbeddingConfig(model=VERTEX_EMBEDDER[0], project=VERTEX_PROJECT,
                                                    location=VERTEX_EMBEDDER[1], dimensions=768))
print(f"LLM: {llm.model}\nembedder: {embedder.model}")

# -------------------------------------------------------------------------------------- 4. EXTRACT
section("4. EXTRACT: run_update reads the documents and fills the store")
# `run_update` is the whole update loop. For every changed document it (a) asks the extractor for concepts,
# (b) checks the result against the ontology and the quotes against the real text, and (c) applies it to the store.
# A document whose result fails the checks is REJECTED as a whole and nothing of it is stored.
if args.server:
    # The index lives on a Ladybug Flight server. It keeps the index between runs, so this is an UPDATE of whatever is
    # already there: documents that did not change are skipped (section 7 shows it). Each document is saved there as one
    # transaction too. The store is the same kind of object as the local one, so nothing below changes.
    try:
        store = open_index(args.server, read_only=False, headers=login)
    except Exception as error:
        sys.exit(f"cannot use the server {args.server}: {error}\nIs it running with --write-token, and is --token the same?")
    held = {c.embedding_model for c in store.concepts_in(SCOPE) if c.embedding_model}
    if held and embedder.model not in held:         # vectors from two models cannot be compared, so search needs one of them
        print(f"WARNING: this index already holds vectors from {sorted(held)}; new concepts get {embedder.model}.")
    where = args.server
else:
    # The store is a DATABASE FILE on disk. A new folder for every build keeps old builds for comparison. (Opening an
    # existing folder instead would make this an UPDATE: unchanged documents would be skipped, as section 7 shows.)
    # The folder name ends with the embedder, because search must use the same one (vectors from two models cannot be compared).
    db_path = BUILDS / f"{now.strftime('%Y%m%d-%H%M%S')}-{args.embedder}" / "index.lbdb"
    db_path.parent.mkdir(parents=True)
    store = LadybugStore(db_path)
    where = db_path
print("database:", where)
extractor = LlmOkfExtractor(llm, embedder=embedder)
started = time.perf_counter()
result = run_update(SCOPE, OnlyThese(), extractor, store, ontology, now)
print(f"applied : {result.applied}")
for unit, report in result.rejected.items():
    print(f"REJECTED {unit}: {report.errors[:3]}")
print(f"took {time.perf_counter() - started:.0f}s | LLM calls={llm.usage.calls} prompt tokens={llm.usage.prompt_tokens} "
      f"output tokens={llm.usage.output_tokens}")
# Each applied document was saved to the database as one transaction. `store.saves` lists the committed saves. A save
# that failed would not be listed, because it would have left nothing behind.
for save in store.saves:
    print(f"  saved {save.unit[:50]:50} {save.statements:4d} statements in one transaction, {save.seconds:.2f}s")

# ------------------------------------------------------------------------------------- 5. INSPECT
section("5. WHAT WAS BUILT: the context tree and its concepts")
registry = store.registry(SCOPE)
concepts = store.concepts_in(SCOPE)


def show_tree(parent=None, depth=0):
    for context in sorted(registry.children(parent), key=lambda c: c.label):
        inside = [c for c in concepts if c.context == context.id]
        print(f"{'    ' * depth}[{context.status}] {context.label}   ({len(inside)} concepts)")
        for c in inside[:5]:
            print(f"{'    ' * depth}    - {c.type}: {c.title}")
        if len(inside) > 5:
            print(f"{'    ' * depth}    ... and {len(inside) - 5} more")
        show_tree(context.id, depth + 1)


show_tree()
print("\nconcepts by type:", dict(Counter(c.type for c in concepts)))
print("relations       :", dict(Counter(r.type for c in concepts for r in c.relations)) or "none")
# New contexts are always DRAFTS. The LLM proposes them; a person promotes or merges them later.

# ------------------------------------------------------------------------------------- 6. EVIDENCE
section("6. EVIDENCE: every concept points at real text, and the pointer can be checked")
# The index kept no text. To see what a piece of evidence says, we RESOLVE it: read the passage back from the source
# and cut out the span. The fingerprint proves it is the same words the LLM quoted (invariant 3).
resolver = SourceResolver(source)
every_evidence = [e for c in concepts for e in c.evidence]
resolutions = resolver.resolve_many(every_evidence, 60, with_content=True)
print("checked", len(every_evidence), "pieces of evidence:", dict(Counter(r.status for r in resolutions.values())))
for c in concepts[:4]:
    e = c.evidence[0]
    print(f"\n  concept : {c.title}   ({c.type})")
    print(f"  meaning : {c.description}")
    print(f"  pointer : {e.resource}  start={e.start} length={e.length}  fingerprint={e.fingerprint[:12]}...")
    print(f"  quote   : {resolutions[e.id].content!r}   [{resolutions[e.id].status}]")

# ---------------------------------------------------------------------------------- 7. IDEMPOTENCE
section("7. UPDATE AGAIN: nothing changed, so nothing is re-read")
calls_before, saves_before = llm.usage.calls, len(store.saves)
again = run_update(SCOPE, OnlyThese(), extractor, store, ontology, now)
print(f"applied: {again.applied}  | new LLM calls: {llm.usage.calls - calls_before}  | new saves: {len(store.saves) - saves_before}")
# run_update compares document versions and re-reads only what changed. Only changed passages ever cost LLM calls.

# ------------------------------------------------------------------------------------------ 8. DATABASE
section("8. DATABASE: what it guarantees, and proof that it kept the index")
# The index is already saved: each document went in as one transaction, so there is nothing more to "save".
# Two things to check before step 2 trusts this database.
#
# (a) EDGES AGREE WITH RELATIONS. A relation is stored as a row, because it may name a concept that does not exist
#     yet. For every relation whose target exists, the database also keeps a graph edge, so that a search can walk the
#     graph. The rows are the truth and the edges are a copy. `check_edges` lists any difference.
problems = store.check_edges(SCOPE)
rows = sum(len(c.relations) for c in concepts)
edges = store.related(SCOPE, [c.id for c in concepts], direction="out")
print(f"relations (rows): {rows} | graph edges: {len(edges)} | waiting for a target that does not exist: {rows - len(edges)}")
print("edges agree with the rows:", "yes" if not problems else problems)
#
# (b) THE DATA IS KEPT, not only in this process. Close the store, open it again (from its file, or from the server),
#     and compare.
before = {c.id: c.model_dump(mode="json") for c in concepts}
contexts_before = len(list(registry.children(None)))
versions_before = {u: v.model_dump() for u, v in store.versions(SCOPE).items()}
store.close()
reopened = open_index(args.server, headers=login) if args.server else LadybugStore(db_path)
same = ({c.id: c.model_dump(mode="json") for c in reopened.concepts_in(SCOPE)} == before
        and {u: v.model_dump() for u, v in reopened.versions(SCOPE).items()} == versions_before
        and len(list(reopened.registry(SCOPE).children(None))) == contexts_before)
print(f"closed and reopened {where if args.server else db_path.name}: {len(before)} concepts, {len(versions_before)} document versions,",
      "all identical" if same else "DIFFERENT (this is a bug)")
reopened.close()
# The version records matter: the next update compares them to the documents, to decide what changed. They are saved
# in the same transaction as the concepts, so a record can never say "done" about a document whose concepts are missing.

if args.server:
    print(f"\nthe index is on the server. Next: bash tutorial/12_retrieval/run.sh search --server {args.server}")
    print("(add --token <token> to the search if the server asks for one)")
else:
    (BUILDS / "LATEST").write_text(str(db_path.parent.name))
    print("\nthis build is now the latest. Next: bash tutorial/12_retrieval/run.sh search")
    print("older builds stay in", BUILDS, "and can be searched with  search --build <folder name>")
embedder.close()
