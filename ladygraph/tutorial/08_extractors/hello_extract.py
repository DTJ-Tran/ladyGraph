"""Live run: SqlSource -> LlmOkfExtractor -> validate -> InMemoryStore, on the shortest finance documents.

    PG_DB_URL=postgresql+psycopg://user:password@host:5432/dbname GEMMA_URL=https://<your-gemma-endpoint> \
    PYTHONPATH=. python tutorial/08_extractors/hello_extract.py
"""
import sys
from datetime import datetime
from pathlib import Path

import requests
import yaml

from ladygraph.core.ontology import Ontology
from ladygraph.core.pipeline import run_update
from ladygraph.core.validity import DEFAULT_TZ
from envcheck import require_env
from ladygraph.extractors.llm_okf import LlmOkfExtractor
from ladygraph.llm import LlmConfig
from ladygraph.llm.adk import create_client
from ladygraph.sources.sql import SqlSource, SqlSourceConfig
from ladygraph.stores.memory import InMemoryStore

HERE = Path(__file__).parent
SCOPE, HOW_MANY = "finance", int(sys.argv[1]) if len(sys.argv) > 1 else 2

require_env("PG_DB_URL", "the Postgres URL of the document database")
API = require_env("GEMMA_URL", "the base URL of your Gemma endpoint")

requests.get(API + "/health", timeout=300)                       # wake the server first
llm = create_client(LlmConfig(backend="litellm", model="google/gemma-4-E4B-it", api_base=API + "/v1",
                              temperature=0.0, timeout_s=300, attempts=2, max_output_tokens=4096))
ontology = Ontology.load(HERE / "ontology.yaml")
source = SqlSource(SqlSourceConfig.model_validate(yaml.safe_load(open(HERE / "sql_source.yaml"))["sources"][0]))
now = datetime.now(DEFAULT_TZ)

# keep the shortest documents that have real text, so one run stays quick
sizes = {u: sum(len(p.text) for p in source.read(SCOPE, u).passages) for u in source.manifest(SCOPE, now)}
keep = set(sorted((u for u in sizes if sizes[u] >= 800), key=sizes.get)[:HOW_MANY])   # skip blank forms


class Subset:                                                    # the Source, limited to `keep`
    scheme, shape = source.scheme, source.shape
    def manifest(self, scope, now): return {u: v for u, v in source.manifest(scope, now).items() if u in keep}
    def read(self, scope, unit): return source.read(scope, unit)
    def next_boundary(self, scope, now): return None


store = InMemoryStore()
extractor = LlmOkfExtractor(llm)
result = run_update(SCOPE, Subset(), extractor, store, ontology, now)
print("applied:", result.applied)
for unit, report in result.rejected.items():
    print("REJECTED", unit, report.errors[:3])
print("concepts:", len(store.concepts), "| contexts:", len(store.registry(SCOPE)._by_id), "| llm:", llm.usage)
reg = store.registry(SCOPE)
from collections import Counter
print("types:", dict(Counter(c.type for c in store.concepts.values())))
print("relations:", dict(Counter(r.type for c in store.concepts.values() for r in c.relations)))
print("contexts:", [c.label for c in reg._by_id.values()])
for c in list(store.concepts.values())[:14]:
    print(f"  [{c.type}] {c.title!r}  ctx={'/'.join(reg.path(c.context))}  ev={len(c.evidence)}  rel={[r.type for r in c.relations]}")
second = run_update(SCOPE, Subset(), extractor, store, ontology, now)
print("second run (nothing changed):", second.applied, "| llm calls:", llm.usage.calls)
