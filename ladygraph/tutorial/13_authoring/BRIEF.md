# Lesson 13: authoring, the term-list builder

**What it is for:** a small translator gets domain terms wrong: acronyms ("KPI"), unit names ("Hội Đồng Rủi Ro", the Risk Board), words that mean something special in your documents. A term list (a glossary) fixes that, but writing hundreds of entries by hand is slow. The `authoring` module builds a *proposed* term list for you, then makes sure nothing in it is trusted until a person says so. It is a side tool: it writes config for a deployment and is never imported when the index runs.

```mermaid
sequenceDiagram
    autonumber
    participant P as Passages
    participant C as Candidate finder<br/>(authoring, patterns)
    participant A as Agent<br/>(Claude Code, a few tools)
    participant W as Web search
    participant R as Repair and cap<br/>(authoring)
    participant G as glossary.proposed.yaml
    actor H as A person
    participant T as Translator gate<br/>(llm/translate.py)

    P->>C: passage text
    C->>A: candidate terms
    loop each candidate
        A->>W: look the term up (a term only, never document text)
        W-->>A: what the term means
        A->>A: decide this term
    end
    A->>R: the agent's answer (may be messy)
    R->>R: repair it and cap the list
    R->>G: write entries, every one marked "proposed"
    Note over G,T: a proposed term is only a hint to the model
    H->>G: approve command
    G->>T: approved terms
    Note over T: an approved term is enforced by the gate
```

**Languages in the examples:** the documents are Vietnamese (the *source* language) and the translator turns them into English (the *target*). Candidates and glossary keys are Vietnamese terms, found in the source text; `en:` is the English each one must become.

**What you learn:** how candidates are found, how an agent's messy answer is made safe, why a web search can only ever be a term (never a sentence of your documents), and the difference between a *proposed* term (a hint to the model) and an *approved* one (enforced by the translator's gate).

**Needs:** nothing for the four scripts, which run offline. The real builder (`run.sh`) needs the gateway and the `claude` CLI; see Run it. `hello_build.py` uses a scripted stand-in for the agent; the rest of the builder runs for real.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_candidates.py` | 32 | **start here.** Finds acronyms and capitalized runs, counted by passages; `ignore`, `known` and your own patterns. |
| `hello_proposals.py` | 55 | an agent's YAML with a slip, a claimed `high` confidence and a term nobody asked about: repaired, dropped, capped, and written as a glossary with `status: proposed`. |
| `hello_search_guard.py` | 23 | shows the agent's only search tool and the code rule that a query must be a term, at most 4 words and 40 characters on one line. In real use an accepted query goes to Tavily, which is a network call. This demo sends only refused queries, so it stays offline. |
| `hello_build.py` | 87 | the whole builder with a scripted agent, then `approve`, then the translator's gate before and after. |
| `ladygraph.yaml` | 22 | the `prompt:` and `glossary_builder:` config for the real builder: engine, gateway, languages, search off, candidate rules. |
| `sample_passages.md` | 13 | seven Vietnamese passages (blank-line separated) for the real builder. |
| `run.sh` | 23 | `doctor`, `dry`, `build` and `approve` for the real builder, with the gateway key defaulted. |

## Run it

The four scripts run offline (the agent is a scripted stand-in):

```bash
PYTHONPATH=. python tutorial/13_authoring/hello_build.py
```

Its files stay in this folder: `_out/stand_in/glossary.proposed.yaml` (plus `_out/stand_in/work/`) for the scripted run, and `_out/real/…` when you set `LADYGRAPH_REAL_AGENT=1`. A new run overwrites the old one. (`run.sh build` writes to `_out/glossary.proposed.yaml` instead.)

### The real builder, through your gateway

`hello_build.py` never calls a gateway. To run the real agent (headless Claude Code, whose model is served by your LiteLLM gateway) on the Vietnamese sample in `sample_passages.md`, use `run.sh`. It reads `ladygraph.yaml` in this folder.

| you need | how |
|---|---|
| the `claude` CLI | `claude --version` |
| the gateway running | `bash tutorial/07_translation/liteLLMExample/run_litellm.sh` in another terminal, from the env that has `litellm[proxy]` (see lesson 07 Dependencies). |
| an engine that can call tools | `engine: nim-fast` in `ladygraph.yaml`, a model alias the gateway serves. The `claude-cli` alias cannot be the engine: it returns text only and has no tool use. Needs `NVIDIA_NIM_API_KEY` in the proxy's environment. |
| the gateway key | `LITELLM_MASTER_KEY`. `run.sh` sets it to `sk-anything`, the proxy's default, unless you export your own in both terminals. |
| web search (optional) | off by default (`search.provider: none`). To let the agent look up public terms, set `provider: tavily` and export `TAVILY_SEARCH_API`. Accepted queries then go to Tavily. |

```bash
bash tutorial/13_authoring/run.sh doctor    # checks the CLI, the gateway and the engine; sends no model request
bash tutorial/13_authoring/run.sh dry       # lists the candidates and the command; runs nothing
bash tutorial/13_authoring/run.sh build     # runs the agent: calls the gateway and spends tokens; takes a few minutes
bash tutorial/13_authoring/run.sh build --trace   # the same, and also shows the agent's thinking and each tool result
bash tutorial/13_authoring/run.sh approve   # approves every proposed entry with confidence high
```

Before the agent starts, `build` says where it works and what each file in that folder is for (`candidates.txt` the terms to decide, `document_chunks.txt` your passages, `work/lexicon_out.yaml` the answer it fills in, and the logs). After that, `-> read candidates.txt` means that file in the work folder; a file anywhere else is shown with its full path. While the agent runs, `build` prints what it does on stderr, one line per step with the seconds since the start: `-> read candidates.txt`, `-> search the web for 'KPI'`, `-> edit lexicon_out.yaml (+2 entries)`, `says: …`. `--trace` adds `thinks:` and `result:` lines (the thinking appears only if the model returns it), and `--quiet` prints only the final summary. The raw events are always kept in `_out/work/harness.jsonl`; `python -m ladygraph.authoring build --help` lists the flags.

Results go to `13_authoring/_out/`: the term list in `_out/glossary.proposed.yaml`, and the agent's work folder `_out/work/` with its turn log (`_out/work/harness.jsonl`), its search log (`_out/work/search_queries.jsonl`) and its raw answer (`_out/work/lexicon_out.yaml`). Delete the folder any time. For your own documents, copy `ladygraph.yaml` into your project and run the CLI with `--source <name>` (see `docs/glossary_builder.example.yaml` and `docs/gateway_contract.md`).

## Good to know

- **`high` has to be earned in code.** The agent's claim stays `high` only if a search for the term was logged, or the documents spell it out ("Kế hoạch kinh doanh (KHKD)", where the words before the bracket start with K-H-K-D). Otherwise it becomes `medium`.
- **Keys are never in the config.** The config names the environment variable that holds the search key.
- **`vi` is a historical key name.** In the glossary file it lists the source-language forms of a term, whatever the language. Terms are stored lowercase.
- **A limitation of the default candidate patterns:** a capitalized word at the start of a sentence joins a following capitalized run, so "Gửi Hội Đồng Rủi Ro" and "Hội Đồng Rủi Ro" count as two different terms. The patterns also cover only plain capitals plus `Đ`, so a term that starts with an accented capital (`Ủy Ban`, `Ư…`) is missed. Add your own `patterns` or `ignore` rules for your documents.
- **Not shown here:** running the real agent. This lesson has no model and no gateway, so it cannot tell you how good a real agent's term list is.
