"""STEP 2 OF 2. Search the index that step 1 built.

    bash tutorial/12_retrieval/run.sh search                          # the demo questions
    bash tutorial/12_retrieval/run.sh search --ask "your question"    # your own question
    bash tutorial/12_retrieval/run.sh search --decider lite           # a different decision model
    bash tutorial/12_retrieval/run.sh search --decider vertex         # Gemini on Vertex AI as the decider

What this teaches: how a question finds its answer, and how to read a search result. Read the numbered sections top to
bottom. Nothing here calls the LLM that built the index; search uses two small models:

    the EMBEDDER  turns the question into a vector, to choose good STARTING PLACES in the context tree
    the DECIDER   reads the question together with a few options and says which option fits (with probabilities)

How one search runs (this is `Searcher`; the numbers match the output of each question):

    question ──► ENTRY    the contexts closest to the question by vector, one depth at a time
             ──► ROUTE    from the top, the decider picks which child context holds the answer, a few at a time
             ──► JUDGE    inside each context reached, the decider picks the concept that answers the question,
                          with "none of these" as an option, so a context that holds no answer scores low
             ──► HOPS     from the best concepts, follow typed relations (APPROVED_BY, ...) one or two steps
             ──► RESOLVE  read the evidence back from the source to show the exact words (and to drop stale ones)

Cosine similarity only chooses where to start. Every decision between topics and concepts is the decider's.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from ladygraph.core.ontology import Ontology                                  # noqa: E402
from ladygraph.core.query import Query                                        # noqa: E402
from ladygraph.decision import DecisionLiteDecider, LexicalDecider, LlmJudgeDecider, SystemOneDecider   # noqa: E402
from envcheck import require_env                                      # noqa: E402
from ladygraph.embedding import LiteRtEmbedder, VertexEmbedder, VertexEmbeddingConfig   # noqa: E402
from ladygraph.llm import LlmConfig                                           # noqa: E402
from ladygraph.llm.adk import create_client                                   # noqa: E402
from ladygraph.retrieval import Searcher                                      # noqa: E402
from ladygraph.stores.index import open_index                                 # noqa: E402
from ladygraph.sources.resolver import SourceResolver                         # noqa: E402
from ladygraph.sources.sql import SqlSource, SqlSourceConfig                  # noqa: E402

# ----------------------------------------------------------------------------------------------- settings
EMBEDDING_MODEL = Path(os.environ.get("EMBEDDING_MODEL_PATH") or ROOT.parent / "embedding_model/embeddinggemma-2-text-270m.litertlm")
SOURCE_CONFIG = ROOT / "tutorial/08_extractors/sql_source.yaml"
ONTOLOGY_FILE = ROOT / "tutorial/08_extractors/ontology.yaml"
VERTEX_LLM = ("gemini-3.8-flash", "global")                         # (model, region) for `--decider vertex`
VERTEX_EMBEDDER = ("gemini-embedding-001", "us-central1")           # (model, region); same as step 1
CACHE = HERE / ".cache"
BUILDS = CACHE / "builds"

# Questions the four documents of step 1 can answer, and one they cannot (it must come back empty).
QUESTIONS = [
    "Hạn mức chi tiếp khách của Khối Khách hàng Cá nhân là bao nhiêu một tháng?",
    "Lái xe được tạm ứng tối đa bao nhiêu tiền mỗi lần ở các đơn vị kinh doanh?",
    "Chi vượt định mức có cần phê duyệt không?",
    "Quyết định 56/2026 thay thế quyết định nào?",
    "Hoa tặng khách hàng có tính vào hạn mức tiếp khách không?",
    "Chính sách nghỉ phép năm của nhân viên là gì?",
]


def section(title: str) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def need_model() -> None:
    """Stop early, before anything slow, when the local embedding model file is missing."""
    if not EMBEDDING_MODEL.is_file():
        print(f"embedding model not found at {EMBEDDING_MODEL}; set EMBEDDING_MODEL_PATH to override", file=sys.stderr)
        raise SystemExit(2)


parser = argparse.ArgumentParser()
parser.add_argument("--decider", choices=["clef", "lite", "lexical", "vertex"], default="clef",
                    help="clef: Clef on Modal (best so far) | lite: DecisionLite, local | lexical: no model, word overlap | "
                         "vertex: Gemini on Vertex AI")
parser.add_argument("--embedder", choices=["litert", "vertex"],
                    help="must match the index; by default it is read from the model recorded on its vectors")
parser.add_argument("--build", help="which build to search: a folder name under .cache/builds (default: the latest)")
parser.add_argument("--server", help="search an index served by ladybug-flight-server, e.g. grpc://localhost:50051 (instead of a build)")
parser.add_argument("--ask", help="ask one question of your own instead of the demo questions")
parser.add_argument("--token", default=os.environ.get("LADYGRAPH_READ_TOKEN") or os.environ.get("LADYGRAPH_WRITE_TOKEN"),
                    help="the server's token, if it has one (default: LADYGRAPH_READ_TOKEN or LADYGRAPH_WRITE_TOKEN)")
args = parser.parse_args()
login = {"authorization": f"Bearer {args.token}"} if args.token else None     # only used with --server

# Settings that come from the environment (see .env.example and the README). Each check stops here, before any network call.
require_env("PG_DB_URL", "the Postgres URL of the document database, e.g. postgresql+psycopg://user:password@host:5432/dbname")
if args.decider == "clef":
    CLEF_URL = require_env("CLEF_URL", "the base URL of your Clef endpoint")
if args.decider == "vertex" or args.embedder == "vertex":
    VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")

# ---------------------------------------------------------------------------------------- 1. LOAD
section("1. OPEN the database that step 1 built")
# Nothing is rebuilt and no document is read here. `open_index` opens what you point it at: a server address
# (`--server grpc://...`), or a build folder (the default: the latest). A build is opened READ-ONLY, so it is never
# changed and a benchmark can read the same build at the same time. This is also how you reuse an older build.
SCOPE = "finance"
build = args.server or args.build or (BUILDS / "LATEST").read_text().strip()
try:
    store = open_index(args.server or BUILDS / build, headers=login)
except Exception as error:
    sys.exit(f"cannot open the index: {error}\nRun step 1 first (bash tutorial/12_retrieval/run.sh build).")
concepts = store.concepts_in(SCOPE)
print(f"{'server' if args.server else 'build'} {build}: {len(store.versions(SCOPE))} documents, {len(concepts)} concepts in "
      f"{sum(1 for _ in store.registry(SCOPE).children(None))} top-level contexts, "
      f"{sum(len(c.relations) for c in concepts)} relations")
if BUILDS.is_dir() and not args.server:
    print("builds available:", ", ".join(sorted(p.name for p in BUILDS.iterdir() if p.is_dir())))
by_evidence = {e.id: c for c in concepts for e in c.evidence}      # evidence id -> the concept it supports

# ------------------------------------------------------------------------------------- 2. the PARTS
section("2. THE PARTS of a Searcher")
# The embedder turns the question into a vector. It must be the one that built the index: vectors from two models cannot
# be compared. Every concept records the model of its vector, so we read it from there unless told.
stored_models = {c.embedding_model for c in concepts if c.embedding_model}
kind = args.embedder or ("vertex" if any(m.startswith("vertex/") for m in stored_models) else "litert")
print(f"vectors in the index come from: {', '.join(sorted(stored_models)) or 'none'} -> embedder {kind}")
if kind == "litert":
    need_model()
    embedder = LiteRtEmbedder(EMBEDDING_MODEL, cache_dir=CACHE)     # EmbeddingGemma, on this machine
else:
    VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")
    embedder = VertexEmbedder(VertexEmbeddingConfig(model=VERTEX_EMBEDDER[0], project=VERTEX_PROJECT,
                                                    location=VERTEX_EMBEDDER[1], dimensions=768))
if args.decider == "clef":
    # Modal stops idle containers, so the first call after a pause can take a few minutes while Clef starts up.
    # Waking it here keeps that wait out of the timing of the first question.
    print("waking the Clef endpoint (can take a few minutes if it was asleep)...")
    requests.get(CLEF_URL + "/health", timeout=600)
    decider = SystemOneDecider(CLEF_URL)                            # Clef: reads the question and the options together
elif args.decider == "vertex":                                      # an LLM rates the options (see decision/llm_judge.py)
    decider = LlmJudgeDecider(create_client(LlmConfig(backend="gemini", model=VERTEX_LLM[0], project=VERTEX_PROJECT,
                                                      location=VERTEX_LLM[1], temperature=0.0)))
elif args.decider == "lite":
    need_model()
    decider = DecisionLiteDecider(EMBEDDING_MODEL)                  # DecisionLite: local; needs its option sets prepared
else:
    decider = LexicalDecider(embedder)                              # no model: the floor every real decider must beat
ontology = Ontology.load(ONTOLOGY_FILE)                             # tells search which relation types it may follow

# A Resolver turns an evidence pointer back into the real words. SourceResolver reads them from the same Source
# that built the index. Search never keeps these words: it only returns them to the caller for this one request.
source = SqlSource(SqlSourceConfig.model_validate(yaml.safe_load(open(SOURCE_CONFIG))["sources"][0]))
searcher = Searcher(store, decider, embedder, ontology=ontology, resolvers={source.scheme: SourceResolver(source)})
print(f"decider: {decider.model}\nembedder: {embedder.model}")
if args.decider == "lite":
    print(f"DecisionLite needs its option sets loaded once: prepared {searcher.prepare(SCOPE)} sets (slow, once)")


def ask(text: str, **options) -> list:
    """Run one search and print it so it can be read: what it did, then each hit."""
    started = time.perf_counter()
    hits = searcher.search(Query(scope=SCOPE, text=text, resolve=True, **options))
    stats = searcher.last_stats
    label = lambda cid: (store.registry(SCOPE).get(cid).label if store.registry(SCOPE).get(cid) else cid)
    print(f"\nQ: {text}")
    print(f"   {time.perf_counter() - started:.1f}s | decider calls: {stats.decider_calls} | "
          f"entry by vector: {[label(c) for c in stats.entry_contexts]}")
    print(f"   routed down  : {[label(c) for c in stats.routed_contexts]}")
    print(f"   judged within: {[label(c) for c in stats.judged_contexts]}")
    if not hits:
        print("   -> no hit. Nothing in the index answers this (and that is the right answer, not an error).")
    for hit in hits[:4]:
        concept = by_evidence[hit.evidence_id]
        print(f"   -> score {hit.score:.2f}   {' > '.join(hit.context_path)}")
        print(f"      concept : [{concept.type}] {concept.title} - {concept.description}")
        print(f"      why     : {' -> '.join(hit.path[:-1])} -> (evidence) {hit.address.split('#')[-1]}")
        print(f"      text    : {(hit.content or '(not resolved)')[:220]!r}  [{hit.resolution}]")
    return hits


# -------------------------------------------------------------------------------------- 3. SEARCH
section("3. SEARCH: ask questions")
for question in [args.ask] if args.ask else QUESTIONS:
    ask(question, hops=0)
# `hops=0` shows each concept by itself. Every hit has a PATH (why it is here), an evidence id, and the live text.

if not args.ask:
    # --------------------------------------------------------------------------------- 4. HOPS
    section("4. HOPS: also return concepts linked to the best hits")
    # `hops` follows typed relations from the best concepts, at most 2 steps, never visiting a concept twice.
    # A concept reached this way scores lower (seed score x 0.8 per hop) and its path shows the relation used.
    # (~TYPE in a path means the relation was followed backwards.) Here the best hit is the limit for business
    # units. It APPLIES_TO the expense "tạm ứng lái xe", and the Head Office limit applies to the same expense,
    # so one hop brings that sibling limit along even though the question did not ask for it.
    print("\n-- without hops (hops=0):")
    ask(QUESTIONS[1], hops=0)
    print("\n-- with one hop:")
    ask(QUESTIONS[1], hops=1)

    # ---------------------------------------------------------------------------- 5. FILTERS
    section("5. FILTERS: access labels and facets are hard limits, applied before anything is returned")
    # `access_filter` lists the labels the caller is cleared for. Everything in this index is labelled
    # 'Công khai nội bộ' (internal), so a caller cleared for nothing gets nothing: no hits, not even weak ones.
    print("\n-- cleared for nothing:")
    ask(QUESTIONS[0], hops=0, access_filter=[])
    print("\n-- cleared for 'Công khai nội bộ':")
    ask(QUESTIONS[0], hops=0, access_filter=["Công khai nội bộ"])
    # `facets` restrict by concept type (or context). The same question, but only `rule` concepts are allowed:
    print("\n-- only concepts of type 'rule':")
    ask(QUESTIONS[0], hops=0, facets={"type": ["rule"]})

embedder.close()
store.close()
