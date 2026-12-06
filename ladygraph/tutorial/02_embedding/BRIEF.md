# Lesson 2: embedders

**What you learn:** an embedder turns text into a list of numbers (a *vector*). Texts with similar meaning get vectors that point the same way, so "which passage answers this question?" becomes "which vector is closest?". Every embedder here has the same two methods, so you can swap one for another.

**Needs:** the EmbeddingGemma file (`embedding_model/embeddinggemma-2-text-270m.litertlm`, or set `EMBEDDING_MODEL_PATH`). It runs on this machine. `--vertex` also needs a Google login.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_embedder.py` | 123 | four numbered sections: 1. a local model embeds text, 2. rank passages for a question, 3. options (shorter vectors, blank text, async, errors), 4. Vertex AI (only with `--vertex`). Every step prints what it learned. |

## Run it

```bash
PYTHONPATH=. python tutorial/02_embedding/hello_embedder.py            # local, no network, no key
PYTHONPATH=. python tutorial/02_embedding/hello_embedder.py --vertex   # also Google
```

The engine caches its compiled model in `.cache/` next to the script (git-ignored), so later runs start faster.

## Good to know

- It is a little over the 100-line target because it prints explanations as it goes.
