# Lesson 4: sources

**What you learn:** a *source* reads a system (a database, a config file, markdown notes) and hands the extractor *Documents* made of *passages*. This lesson shows the two kinds: a SQL source, and the flat sources (JSON, markdown) that need no database.

**Needs:** `hello_flat_sources.py` needs nothing. `hello_sql_source.py` needs a Postgres database (`PG_DB_URL`). `hello_flat_index.py` needs a Flight server, an embedding file and (unless `--no-llm`) an LLM.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_flat_sources.py` | 36 | **start here.** Loads the sample config, plans an update, and prints every Document with its passages. No model, no database. |
| `hello_sql_source.py` | 30 | reads a SQL source: the scope, the valid documents, then one Document with its passages. |
| `sql_source.yaml` | 106 | the config behind it: connections, tables, queries, and how rows map to a Document. |
| `hello_flat_index.py` | 143 | the whole path for config and markdown: entries a person already described become concepts with no LLM, an LLM reads only entries with prose, then the index is stored and searched. |
| `flat/` | | the sample data: JSON blueprints, a markdown note, a `ladygraph.yaml` and its ontology. |
| `run.sh` | 4 | runs `hello_sql_source.py`. |

## Run it

```bash
PYTHONPATH=. python tutorial/04_sources/hello_flat_sources.py [--unit <unit>]     # offline
PG_DB_URL=postgresql+psycopg://user:password@host:5432/db bash tutorial/04_sources/run.sh
```

## Good to know

- `hello_flat_index.py` is over the 100-line target. Read `hello_flat_sources.py` first; the index script builds on it.
