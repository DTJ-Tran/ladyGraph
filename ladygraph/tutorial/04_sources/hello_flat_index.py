"""Index config and markdown end to end, store the index on a Flight server, then search it.

    ladybug-flight-server --db /tmp/flat.lbdb --port 50071 --write-token <token> --no-demo      # a scratch server
    export GEMMA_URL=<base url of your Gemma endpoint>        # the default LLM (--llm gemma)
    PYTHONPATH=. python tutorial/04_sources/hello_flat_index.py --server grpc://localhost:50071 --token <token>

Entries a person already described (a routing rule with keywords, a glossary term, a taxonomy) become concepts with no
LLM, and their keywords are words that search matches. Only entries with prose to read go to the LLM. Options:
  --llm vertex     Gemini on Vertex AI instead: export VERTEX_PROJECT=<your-gcp-project> and sign in with
                   `gcloud auth application-default login`. `gemini-3.5-flash` works in asia-southeast1, `gemini-3.8-flash`
                   in global; your organization may block Vertex from some networks.
  --no-llm         index only the declared entries. Needs no LLM and no login.
Without --server the index is a local file under .cache/. The sources are the sample blueprint and note in flat/.
Also needs the EmbeddingGemma file (utils/embedding_model, or EMBEDDING_MODEL_PATH), which runs on this machine.
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import requests

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from ladygraph.core.ontology import Ontology                                  # noqa: E402
from ladygraph.core.pipeline import run_update                                # noqa: E402
from ladygraph.core.query import Query                                        # noqa: E402
from ladygraph.core.validity import DEFAULT_TZ                                # noqa: E402
from ladygraph.decision import DecisionLiteDecider                            # noqa: E402
from ladygraph.embedding import LiteRtEmbedder                                # noqa: E402
from envcheck import require_env                                    # noqa: E402
from ladygraph.extractors.declared import DeclaredExtractor, DeclaredOrLlm    # noqa: E402
from ladygraph.extractors.llm_okf import LlmOkfExtractor                      # noqa: E402
from ladygraph.extractors.reading import ReadingExtractor                    # noqa: E402
from ladygraph.llm import LlmConfig                                           # noqa: E402
from ladygraph.llm.adk import create_client                                   # noqa: E402
from ladygraph.retrieval import SearchConfig, Searcher, calibrate             # noqa: E402
from ladygraph.sources.combined import CombinedSource                         # noqa: E402
from ladygraph.sources.factory import load_sources                            # noqa: E402
from ladygraph.sources.resolver import SourceResolver                         # noqa: E402
from ladygraph.stores.index import open_index                                 # noqa: E402

MODEL_FILE = Path(os.environ.get("EMBEDDING_MODEL_PATH") or ROOT.parent / "embedding_model/embeddinggemma-2-text-270m.litertlm")
QUESTIONS = ["Where is a question about entertainment costs sent?", "What is the cap on entertainment costs?",
             "What does TSCĐ stand for?", "What happens to a complaint?"]

parser = argparse.ArgumentParser()
parser.add_argument("--server", help="a Ladybug Flight server, e.g. grpc://localhost:50071 (default: a local file)")
parser.add_argument("--token", default=os.environ.get("LADYGRAPH_WRITE_TOKEN"), help="the server's write token")
parser.add_argument("--config", default=str(HERE / "flat/ladygraph.yaml"), help="sources to index; ontology.yaml is read next to it")
parser.add_argument("--scope", default="finance", help="the scope (domain) to index into")
parser.add_argument("--ask", action="append", help="a question to search for; repeat it (default: questions about the sample)")
parser.add_argument("--evidence", type=int, default=1,
                    help="evidence pointers returned per concept; more than 1 also returns the sentences that give it context, such as a contact")
parser.add_argument("--min-cosine", type=float, default=None,
                    help="relevance gate: a question whose closest concept has a lower cosine gets no answer (off by default)")
parser.add_argument("--off-topic", action="append",
                    help="a question the index must not answer; repeat it. Prints a suggested --min-cosine, using the --ask questions as answerable")
parser.add_argument("--no-llm", action="store_true",
                    help="index only the entries that need no LLM (rules, glossary, taxonomy); no Google login needed")
parser.add_argument("--llm", choices=["gemma", "vertex"], default="gemma",
                    help="gemma: Gemma on your own endpoint (GEMMA_URL) | vertex: Gemini on Vertex AI")
parser.add_argument("--model", default="gemini-3.5-flash", help="the Gemini model, with --llm vertex")
parser.add_argument("--location", default="asia-southeast1")
args = parser.parse_args()
SCOPE = args.scope
if not args.no_llm and args.llm == "gemma":
    GEMMA_URL = require_env("GEMMA_URL", "the base URL of your Gemma endpoint")
if not args.no_llm and args.llm == "vertex":
    project = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")
if not MODEL_FILE.is_file():
    sys.exit(f"embedding model not found at {MODEL_FILE}; set EMBEDDING_MODEL_PATH to override")

# 1. Sources: the JSON blueprint and the markdown note, both flattened into Documents. CombinedSource lets them share
#    one scope. Without it, the second source would see the first one's documents as deleted.
sources = load_sources(args.config)
combined = CombinedSource(*sources.values())
now = datetime.now(DEFAULT_TZ)
print(f"units: {len(combined.manifest(SCOPE, now))} from {list(sources)}")

# 2. The models: an LLM reads the entries that have prose, EmbeddingGemma (local) makes vectors.
llm = reading_llm = None


def make_llm(max_output_tokens: int, attempts: int, thinking: str = "default"):
    if args.llm == "gemma":
        return create_client(LlmConfig(backend="litellm", model="google/gemma-4-E4B-it", api_base=GEMMA_URL + "/v1",
                                       temperature=0.0, timeout_s=300, attempts=attempts, max_output_tokens=max_output_tokens, thinking=thinking))
    return create_client(LlmConfig(backend="gemini", model=args.model, project=project, location=args.location,
                                   temperature=0.0, timeout_s=300, attempts=attempts, max_output_tokens=max_output_tokens, thinking=thinking))


if not args.no_llm:
    if args.llm == "gemma":
        requests.get(GEMMA_URL + "/health", timeout=300)             # wakes the server if it was asleep
    llm = make_llm(4096, 2)                                          # extraction answers are long JSON lists
    reading_llm = make_llm(768, 1, thinking="off")                    # a reading is 150 to 250 tokens and needs no reasoning. Gemini counts
                                                                     # its thinking against the cap, so with thinking on, 768 cuts the answer off
embedder = LiteRtEmbedder(MODEL_FILE, cache_dir=HERE / ".cache")
ontology = Ontology.load(Path(args.config).parent / "ontology.yaml")

# 3. The store: a Flight server (every document is one transaction) or a local file.
headers = {"authorization": f"Bearer {args.token}"} if args.token else None
store = open_index(args.server or HERE / ".cache/flat-index", read_only=False, headers=headers)

# 4. Update. An entry a person already described (a rule with keywords, a glossary term) becomes a concept with no LLM,
#    and its keywords become words that search matches. Only entries with prose to read go to Gemini.
#    The second run finds nothing changed, so it makes no LLM calls.
declared = DeclaredExtractor(embedder=embedder)
# A rule or `auto:` with `rewrite: true` makes the LLM write each entry as cohesive prose first (extractors/reading.py).
extractor = declared if llm is None else DeclaredOrLlm(declared, ReadingExtractor(LlmOkfExtractor(llm, embedder=embedder), reading_llm))
llm_calls = lambda: 0 if llm is None else llm.usage.calls
first = run_update(SCOPE, combined, extractor, store, ontology, now)
print(f"first run : applied={len(first.applied)} rejected={ {u: r.errors[:2] for u, r in first.rejected.items()} } llm calls={llm_calls()}")
calls = llm_calls()
second = run_update(SCOPE, combined, extractor, store, ontology, now)
print(f"second run: applied={len(second.applied)} (nothing changed) new llm calls={llm_calls() - calls}")
concepts = store.concepts_in(SCOPE)
print(f"index: {len(concepts)} concepts, {sum(len(c.relations) for c in concepts)} relations")
for c in concepts:
    print(f"  [{c.type}] {c.title}  ({len(c.evidence)} evidence)")

# 5. Search. Evidence is a pointer, so each hit is resolved back to the live text through the source that owns it.
searcher = Searcher(store, DecisionLiteDecider(MODEL_FILE), embedder, ontology=ontology, config=SearchConfig(max_evidence=args.evidence, min_cosine=args.min_cosine),
                    resolvers={s.scheme: SourceResolver(s) for s in sources.values()})
searcher.prepare(SCOPE)
if args.off_topic:                                  # measure a cut-off for this embedder and this index (no Decider call)
    print("\ncalibration:\n" + calibrate(searcher, SCOPE, args.off_topic, args.ask or QUESTIONS).summary())
by_evidence = {e.id: c for c in concepts for e in c.evidence}
for question in args.ask or QUESTIONS:
    print(f"\nQ: {question}")
    found = searcher.search(Query(scope=SCOPE, text=question, resolve=True, hops=0))
    if not found and searcher.last_stats.gated:
        print(f"   no answer: the closest concept has cosine {searcher.last_stats.best_cosine:.2f}, below --min-cosine {args.min_cosine}")
    for hit in found[:3]:
        concept = by_evidence[hit.evidence_id]
        print(f"   {hit.score:.2f} [{concept.type}] {concept.title}  <- {hit.address.split('://')[0]}://...#{hit.address.split('#')[-1]}")
        print(f"        {(hit.content or '(not resolved)')[:150]!r} [{hit.resolution}]")
embedder.close()
store.close()
