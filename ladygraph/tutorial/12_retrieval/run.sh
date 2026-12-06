#!/usr/bin/env bash
# Usage:  bash tutorial/12_retrieval/run.sh build            # step 1: extract the documents into an index (minutes)
#         bash tutorial/12_retrieval/run.sh search [options]  # step 2: ask questions of the saved index (seconds)
#         bash tutorial/12_retrieval/run.sh search --ask "your question" --decider lexical
#         bash tutorial/12_retrieval/run.sh bench --rounds 5          # p50 / p95 of a search for each decider
#         bash tutorial/12_retrieval/run.sh build --llm vertex --embedder vertex   # Google instead of Gemma/EmbeddingGemma
#         bash tutorial/12_retrieval/run.sh search --decider vertex                # Gemini as the decider
#
# Run it from the ladyGraph folder, in the Python environment that has the project's dependencies
# (google-adk, mediapipe, litert-lm-api, sqlalchemy). Activate it first.
set -euo pipefail
if [ -z "${PG_DB_URL:-}" ]; then echo "Set PG_DB_URL to the Postgres URL of the document database (see .env.example and the README)" >&2; exit 2; fi
export PG_DB_URL
export PYTHONPATH=.
step="${1:-}"; shift || true
case "$step" in
  build)  python tutorial/12_retrieval/01_build_index.py "$@" ;;
  search) python tutorial/12_retrieval/02_search.py "$@" ;;
  bench)  python tutorial/12_retrieval/03_bench_search.py "$@" ;;
  *) echo "usage: $0 build [--llm gemma|vertex] [--embedder litert|vertex] [--server grpc://... --token T] | search [--ask \"question\"] [--decider clef|lite|lexical|vertex] | bench [--deciders clef,lite,vertex] [--rounds N] [--build FOLDER | --server grpc://...]"; exit 1 ;;
esac
