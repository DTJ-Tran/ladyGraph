# Lesson 3: the LLM client

**What it is for:** ladyGraph calls language models in many places (reading a document, placing a concept, translating, checking). The `llm` module gives all of them one interface, so the rest of the code never cares whether the model is Gemini, a gateway you run (LiteLLM, which can serve a Claude or Gemma alias), or a model file on your own machine.

```
client.complete(system, prompt, Schema)   ->  an object of that Schema, already checked
client.complete_text(system, prompt)      ->  a plain string (local client and the fake)
```

**What you learn:** ask for a typed answer, ask for plain text, count calls, handle a failure, and pick a model with config instead of code.

**Needs:** nothing. Both scripts run with a scripted stand-in. Set `LITERT_LLM_MODEL` to run `hello_llm.py` on a real local model.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_llm.py` | 45 | **start here.** A typed answer (`Fact`), a plain-text answer, the call counter, and an `LlmError`. Switches to a real local model when `LITERT_LLM_MODEL` is set. |
| `hello_llm_config.py` | 34 | `LlmConfig` for a gateway and for a local file, its defaults, what a wrong value does, and why a local client fails only at its first call. |

## Run it

```bash
PYTHONPATH=. python tutorial/03_llm/hello_llm.py
LITERT_LLM_MODEL=/path/gemma.litertlm LITERT_LLM_DEVICE=gpu PYTHONPATH=. python tutorial/03_llm/hello_llm.py
```

## Good to know

- **Device must match the model file.** `LITERT_LLM_DEVICE` picks the backend: `cpu` (the default), `gpu` or `npu`. A `.litertlm` file is built for one backend, so a `-gpu` file on `cpu` can fail with `tf_lite_prefill_decode not found in the model` (`NOT_FOUND`). Set `LITERT_LLM_DEVICE=gpu` for it, or use a CPU model such as `gemma3-1b-it-int4.litertlm`.
- A key is never written in config. `api_key_env` names the environment variable that holds it.
- The stand-in answers from a script, so its output is the same every time. A real model's wording will differ.
