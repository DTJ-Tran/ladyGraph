if [ -z "${PG_DB_URL:-}" ]; then echo "Set PG_DB_URL to the Postgres URL of the document database (see .env.example and the README)" >&2; exit 2; fi
export PG_DB_URL
PYTHONPATH=. python tutorial/08_extractors/hello_extract.py