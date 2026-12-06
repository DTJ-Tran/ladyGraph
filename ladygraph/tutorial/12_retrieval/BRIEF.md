# Lesson 12: the whole system, build and search

**What you learn:** how the parts fit. Step 1 reads real documents from a database and builds an index. Step 2 asks the index questions. Step 3 measures how fast a search is. A walk through the output is in `README.md` here.

**Needs:** a Postgres database with the documents (`PG_DB_URL`), an LLM (Gemma on your endpoint, or Gemini on Vertex AI), and the EmbeddingGemma file. The build takes minutes.

## Files

| file | lines | what it does |
|---|---|---|
| `run.sh` | 21 | the one command for all three steps: `build`, `search`, `bench`. |
| `01_build_index.py` | 291 | step 1: read documents, extract concepts, embed, and save an index in `.cache/builds/<date-time>/`. |
| `02_search.py` | 215 | step 2: open the newest build and answer the demo questions, or your own with `--ask`. |
| `03_bench_search.py` | 159 | step 3 (optional): p50, p95 and max search time for each decider. |
| `04_graph_create.ipynb` | | a notebook that opens a finished build with the Ladybug library and draws it as a graph. It needs `yfiles_jupyter_graphs_for_kuzu`, and the build folder name in its first cell is fixed: change it to one of yours. |
| `README.md` | 125 | the long walk through: the parts, three ideas to hold on to, and what the output means. |
| `.cache/` | | build output (git-ignored). Safe to delete; a build recreates it. |

## Run it

```bash
export PG_DB_URL=postgresql+psycopg://user:password@host:5432/db
bash tutorial/12_retrieval/run.sh build
bash tutorial/12_retrieval/run.sh search --ask "your question" --decider lexical
```

Options: `--llm gemma|vertex`, `--embedder litert|vertex`, `--decider clef|lite|lexical|vertex`, `--server grpc://host:port --token <t>`.

## Good to know

- Three scripts are well over the 100-line target. They are the real demo, not a hello world; read `README.md` first.
