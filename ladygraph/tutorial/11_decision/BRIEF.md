# Lesson 11: deciders

**What you learn:** a *decider* reads a text and some options and says which option fits. Search uses it to choose between topics and between concepts. Every decider returns the same thing (probabilities, with a "none of these" answer), so one can replace another.

**Needs:** one thing per script, so run only the one you can.

## Files

| file | lines | needs |
|---|---|---|
| `hello_decisionLite.py` | 35 | **start here if you have the model file.** A decision model that runs on this machine: no server, no key, no cost. Reads English. Needs the EmbeddingGemma file (`EMBEDDING_MODEL_PATH`). |
| `hello_clef.py` | 19 | the Clef endpoint over HTTP. Needs `CLEF_URL`. |
| `hello_llm_judge_gemma.py` | 41 | an LLM rates how well the text fits each option from 0 to 10, and the ratings become probabilities. Gemma on your own endpoint (`GEMMA_URL`). |
| `hello_llm_judge_vertex.py` | 41 | the same judge with Gemini on Vertex AI. Needs a Google login. |

## Run it

```bash
PYTHONPATH=. python tutorial/11_decision/hello_decisionLite.py
```

Each script builds a few `Option(key, description)` objects, calls `decider.pick(text=..., options=...)` once, and prints the result.
