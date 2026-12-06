"""STEP 3 (optional). How fast is a search, for each decider? Prints p50, p95 and max per decider.

    bash tutorial/12_retrieval/run.sh bench                                  # clef, lite, vertex; 5 rounds
    bash tutorial/12_retrieval/run.sh bench --server grpc://localhost:50051   # an index on a Flight server
    bash tutorial/12_retrieval/run.sh bench --deciders clef,vertex --rounds 10

What it measures: the time from `searcher.search(...)` to its hits, for the same questions, with the index and the models
already loaded. It includes embedding the question, the decider calls, and reading the live text back from Postgres.
It does NOT include loading the index or the models (that happens once, and is reported as "setup").

How to read it:
  * p50 is the typical search, p95 is "19 searches in 20 are faster than this". With few samples p95 is close to the
    slowest one: 35 samples make p95 the second-slowest. Use `--rounds` for more.
  * The deciders take turns on each question, so a slow minute on the network or machine hits all of them alike.
  * The first call of each decider is a WARM-UP and is not counted: Clef may be waking on Modal (minutes), DecisionLite
    loads its option sets, Vertex opens its connection. The warm-up time is printed, because a user can meet it too.
  * The embedder is the one that made the stored vectors (their model name is recorded), shared by all deciders.
  * Quality is not measured here. "hits" only checks that a decider returned something.
"""
import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from ladygraph.core.ontology import Ontology                                  # noqa: E402
from ladygraph.core.query import Query                                        # noqa: E402
from ladygraph.decision import DecisionLiteDecider, LlmJudgeDecider, SystemOneDecider   # noqa: E402
from envcheck import require_env                                      # noqa: E402
from ladygraph.embedding import LiteRtEmbedder, VertexEmbedder, VertexEmbeddingConfig   # noqa: E402
from ladygraph.llm import LlmConfig                                           # noqa: E402
from ladygraph.llm.adk import create_client                                   # noqa: E402
from ladygraph.retrieval import Searcher                                      # noqa: E402
from ladygraph.sources.resolver import SourceResolver                         # noqa: E402
from ladygraph.sources.sql import SqlSource, SqlSourceConfig                  # noqa: E402
from ladygraph.stores.index import open_index                                 # noqa: E402

EMBEDDING_MODEL = Path(os.environ.get("EMBEDDING_MODEL_PATH") or ROOT.parent / "embedding_model/embeddinggemma-2-text-270m.litertlm")
VERTEX_LLM, VERTEX_EMBEDDER = ("gemini-3.8-flash", "global"), ("gemini-embedding-001", "us-central1")
SOURCE_CONFIG, ONTOLOGY_FILE = ROOT / "tutorial/08_extractors/sql_source.yaml", ROOT / "tutorial/08_extractors/ontology.yaml"
CACHE = HERE / ".cache"
SCOPE = "finance"
QUESTIONS = [
    "traveling expense for ceo",
    "Hạn mức chi tiếp khách của Khối Khách hàng Cá nhân là bao nhiêu một tháng?",
    "Lái xe được tạm ứng tối đa bao nhiêu tiền mỗi lần ở các đơn vị kinh doanh?",
    "Chi vượt định mức có cần phê duyệt không?",
    "Quyết định 56/2026 thay thế quyết định nào?",
    "Hoa tặng khách hàng có tính vào hạn mức tiếp khách không?",
    "Chính sách nghỉ phép năm của nhân viên là gì?",
]

def need_model() -> None:
    """Stop early, before anything slow, when the local embedding model file is missing."""
    if not EMBEDDING_MODEL.is_file():
        print(f"embedding model not found at {EMBEDDING_MODEL}; set EMBEDDING_MODEL_PATH to override", file=sys.stderr)
        raise SystemExit(2)


parser = argparse.ArgumentParser()
parser.add_argument("--deciders", default="clef,lite,vertex", help="comma list of: clef, lite, vertex")
parser.add_argument("--rounds", type=int, default=5, help="how many times to go through the questions")
parser.add_argument("--build", help="a folder under .cache/builds (default: the latest)")
parser.add_argument("--server", help="an index served by ladybug-flight-server, e.g. grpc://localhost:50051")
parser.add_argument("--token", default=os.environ.get("LADYGRAPH_READ_TOKEN") or os.environ.get("LADYGRAPH_WRITE_TOKEN"),
                    help="the server's token, if it has one (default: LADYGRAPH_READ_TOKEN or LADYGRAPH_WRITE_TOKEN)")
args = parser.parse_args()
login = {"authorization": f"Bearer {args.token}"} if args.token else None     # only used with --server
names = [n.strip() for n in args.deciders.split(",") if n.strip()]

# Settings that come from the environment (see .env.example and the README). Each check stops here, before any network call.
require_env("PG_DB_URL", "the Postgres URL of the document database, e.g. postgresql+psycopg://user:password@host:5432/dbname")
if "clef" in names:
    CLEF_URL = require_env("CLEF_URL", "the base URL of your Clef endpoint")
if "vertex" in names:
    VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")


def percentile(values: list[float], p: float) -> float:
    """Nearest rank: the smallest value that at least p percent of the samples are at or below."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


# ------------------------------------------------------------------------------------------------ setup
setup_started = time.perf_counter()
build = args.server or args.build or (CACHE / "builds/LATEST").read_text().strip()
store = open_index(args.server or CACHE / "builds" / build, headers=login)           # read-only: a search can run on the same build meanwhile
models = {c.embedding_model for c in store.concepts_in(SCOPE) if c.embedding_model}
if any(m.startswith("vertex/") for m in models):                      # the embedder is the one that made the stored vectors
    VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")
    embedder = VertexEmbedder(VertexEmbeddingConfig(model=VERTEX_EMBEDDER[0], project=VERTEX_PROJECT,
                                                    location=VERTEX_EMBEDDER[1], dimensions=768))
else:
    need_model()
    embedder = LiteRtEmbedder(EMBEDDING_MODEL, cache_dir=CACHE)
source = SqlSource(SqlSourceConfig.model_validate(yaml.safe_load(open(SOURCE_CONFIG))["sources"][0]))
ontology = Ontology.load(ONTOLOGY_FILE)


def make_decider(name: str):
    if name == "clef":
        requests.get(CLEF_URL + "/health", timeout=900)              # wakes Modal if it was asleep: can take minutes
        return SystemOneDecider(CLEF_URL)
    if name == "lite":
        need_model()
        return DecisionLiteDecider(EMBEDDING_MODEL)
    return LlmJudgeDecider(create_client(LlmConfig(backend="gemini", model=VERTEX_LLM[0], project=VERTEX_PROJECT,
                                                   location=VERTEX_LLM[1], temperature=0.0)))


searchers = {}
for name in names:
    searchers[name] = Searcher(store, make_decider(name), embedder, ontology=ontology,
                               resolvers={source.scheme: SourceResolver(source)})
    if name == "lite":
        searchers[name].prepare(SCOPE)                               # DecisionLite loads its option sets once (slow)
print(f"build {build} | embedder {embedder.model} | questions {len(QUESTIONS)} x rounds {args.rounds} | "
      f"setup {time.perf_counter() - setup_started:.0f}s")


def run(name: str, question: str) -> tuple[float, int, int, int]:
    """(seconds, hits, decider calls, errors) of one search."""
    started = time.perf_counter()
    hits = searchers[name].search(Query(scope=SCOPE, text=question, resolve=True, hops=0))
    stats = searchers[name].last_stats
    return time.perf_counter() - started, len(hits), stats.decider_calls, len(stats.errors)


# ------------------------------------------------------------------------------------------------ warm-up
print("\nwarm-up (not counted):")
for name in names:
    seconds, hits, calls, errors = run(name, QUESTIONS[0])
    print(f"  {name:7} {seconds:6.1f}s  hits={hits}  decider calls={calls}  errors={errors}")

# ------------------------------------------------------------------------------------------------ measure
samples = {name: [] for name in names}
for round_number in range(args.rounds):
    for question in QUESTIONS:
        for name in names:                                           # take turns, so drift hits everyone alike
            samples[name].append(run(name, question))
    print(f"  round {round_number + 1}/{args.rounds} done", flush=True)

print(f"\n{'decider':8} {'n':>4} {'p50':>7} {'p95':>7} {'max':>7} {'mean':>7}   {'calls/search':>12} {'no-hit':>7} {'errors':>7}")
for name in names:
    times = [s[0] for s in samples[name]]
    print(f"{name:8} {len(times):4d} {percentile(times, 50):6.1f}s {percentile(times, 95):6.1f}s {max(times):6.1f}s "
          f"{statistics.mean(times):6.1f}s   {statistics.mean(s[2] for s in samples[name]):12.1f} "
          f"{sum(1 for s in samples[name] if s[1] == 0):7d} {sum(s[3] for s in samples[name]):7d}")
store.close()
