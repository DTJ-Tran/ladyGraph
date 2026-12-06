# Lesson 7: translation with positions, escalation and checking

**What it is for:** a tagger works best in one language, but ladyGraph's rule is that evidence must be a verbatim span of the ORIGINAL text. The `translation` module lets you translate first and still point back: it cuts the original into lines with their positions, translates them as numbered lines, and keeps the numbering, so line 2 of the translation is line 2 of the original. Two more parts make that safe and cheap: *escalation* (a cheap model first, a stronger one only when a check fails) and *verification* (a second model reports errors).

**What you learn:** aligned translation and its offsets, a step chain with a check, and how a checker's verdict is trusted or not.

**Needs:** nothing to start: all four scripts use stand-ins. Real models are optional; see *Dependencies* below.

## Dependencies: what to prepare

`hello_aligned.py`, `hello_escalate.py` and `hello_verify.py` need nothing. `hello_compare.py` also runs on stand-ins with nothing. Prepare the rest only for the side you want to make real:

| to run | you need | check |
|---|---|---|
| any script | the `ladygraph` environment: `conda env create -f docs/environment.yml` (or `pip install -r docs/requirements.txt`), run from `ladyGraph/`. It already includes `google-adk`, `litellm[proxy]` and `litert-lm-api` for the rows below. | `PYTHONPATH=. python tutorial/07_translation/hello_escalate.py` |
| **local side** (`LITERT_LLM_MODEL`) | `litert-lm-api` installed; a `.litertlm` model file (for example `Graphindex/model/gemma3-1b-it-int4.litertlm`); `LITERT_LLM_DEVICE` set to the backend the file was built for | `pip list \| grep litert-lm` |
| **Claude side** (`CLAUDE_GATEWAY_URL`) | `google-adk` and `litellm[proxy]` (ladyGraph's client talks to the gateway through them); the proxy running from `liteLLMExample/run_litellm.sh`; `CLAUDE_MODEL=claude-cli` | `curl localhost:4000/v1/models -H "Authorization: Bearer sk-anything"` lists `claude-cli` |
| `claude-cli` alias | the `claude` command (Claude Code) installed and signed in; each call starts a new `claude -p` process, is slow, and is capped at $1 | `claude --version` |
| other gateway aliases (`nim-big`, `nim-fast`, `gemma-e4b`) | not needed for Claude. `nim-*` need `NVIDIA_NIM_API_KEY`; `gemma-e4b` needs the Modal endpoint named in the config to be up | |

Notes:
- Start the proxy with the same Python environment that has `litellm[proxy]` (for example the `vkist_ultra` conda env). A different Python can fail with `No module named 'apscheduler'`.
- `liteLLMExample/` holds the proxy config (`liteLLMExample/litellm_config.yaml`), the `claude-cli` handler (`liteLLMExample/custom_handler.py`) and the start script (`liteLLMExample/run_litellm.sh`). LiteLLM looks for the handler next to the config, so keep them together.
- `liteLLMExample/strip_thinking.py` is a proxy callback that removes old `thinking` blocks from the request history. Without it, Claude Code (lesson 13's real builder) fails on its second turn with `500 'NoneType' object has no attribute 'choices'`, because the `nvidia_nim` route cannot take a history that contains thinking. Restart the proxy after changing the config.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_aligned.py` | 44 | **start here.** Translates three lines, forgets one on purpose, and shows the missing line translated again alone, plus each line's position in the original and a number check. |
| `hello_escalate.py` | 35 | four cases: escalate, do not escalate, a stronger step that does no better is not kept, a step that adds a search result to the hint. |
| `hello_verify.py` | 36 | a checking model's verdicts, one wrongly attached verdict that is not trusted, and a verdict turned into an escalation check. |
| `hello_compare.py` | 86 | **experiment.** The same passage translated by a local model and by Claude, shown line by line with each line's number check, and whether the two agree. Runs on two stand-ins; either side can be made real. |

## Run it

```bash
PYTHONPATH=. python tutorial/07_translation/hello_aligned.py
LITERT_LLM_MODEL=/path/gemma.litertlm 
LITERT_LLM_DEVICE=cpu
PYTHONPATH=. python tutorial/07_translation/hello_aligned.py
```

## Experiment: local model vs Claude

```bash
# terminal 1: the gateway
bash tutorial/07_translation/liteLLMExample/run_litellm.sh
# terminal 2: Claude through it (add the two LITERT_LLM_* variables for a real local model too)
CLAUDE_GATEWAY_URL=http://localhost:4000/v1 CLAUDE_MODEL=claude-cli \
PYTHONPATH=. python tutorial/07_translation/hello_compare.py
```

- Claude goes through a LiteLLM gateway you run. `CLAUDE_MODEL` is the alias the gateway knows (`claude-cli` in `liteLLMExample/`), not an Anthropic model id. The gateway key is `LITELLM_MASTER_KEY`: `liteLLMExample/run_litellm.sh` starts the proxy with it (default `sk-anything`) and `hello_compare.py` sends the same value, so set it once in both terminals.
- Leave a side's variables unset and it uses a stand-in, so you can run Claude alone or the local model alone.
- Both sides use the same `AlignedTranslator`, prompts and passage, so a difference comes from the model. The number check only catches changed numbers; read lines that differ against the original yourself.

## Good to know

- **Device must match the model file.** `LITERT_LLM_DEVICE` picks the backend: `cpu` (the default), `gpu` or `npu`. A `.litertlm` file is built for one backend, so a `-gpu` file on `cpu` can fail with `tf_lite_prefill_decode not found in the model` (`NOT_FOUND`). Set `LITERT_LLM_DEVICE=gpu` for it, or use a CPU model such as `gemma3-1b-it-int4.litertlm`.
- A checker is a report. It never edits a translation and never marks a concept verified. "Claude as the checker" means a Claude model served by a gateway you run; ladyGraph does not call it directly.
- Passing the number check does not make a translation right. It catches only the most expensive slip.
