"""Experiment: translate the same passage with a local model and with Claude, and compare them line by line.

    PYTHONPATH=. python tutorial/07_translation/hello_compare.py            # two stand-ins: no model, no network

    # terminal 1: the gateway (see liteLLMExample/; needs the Dependencies in BRIEF.md)
    bash tutorial/07_translation/liteLLMExample/run_litellm.sh
    # terminal 2: Claude through the gateway, and optionally a real local model
    CLAUDE_GATEWAY_URL=http://localhost:4000/v1 CLAUDE_MODEL=claude-cli \\
    [LITERT_LLM_MODEL=/path/gemma.litertlm LITERT_LLM_DEVICE=cpu] \\
    PYTHONPATH=. python tutorial/07_translation/hello_compare.py

Environment variables (a side whose variables are unset uses a stand-in, so either side can run alone):
    CLAUDE_GATEWAY_URL   the gateway's OpenAI-style address, e.g. http://localhost:4000/v1
    CLAUDE_MODEL         the model alias the gateway serves (claude-cli in liteLLMExample)
    LITELLM_MASTER_KEY   the gateway key. The proxy and this script read the same variable; unset means sk-anything on both
                         sides; if you set your own, export it in BOTH terminals
    LITERT_LLM_MODEL     path of a .litertlm file, for the local side
    LITERT_LLM_DEVICE    cpu (default), gpu or npu; must match how the model file was built

Each model is just a function `ask(prompt) -> text`, so the same AlignedTranslator runs both. Claude is reached through a LiteLLM
gateway you run, never directly: ladyGraph does not call Anthropic.
"""
import os

from pydantic import BaseModel

from ladygraph.translation import AlignedConfig, AlignedTranslator

BOOK = {"El límite es 5 por persona.": "The limit is 5 per person.",
        "La Oficina A aprueba.": "Office A approves.",
        "Se permite un 10% más.": "A 10% extra is allowed."}
PASSAGE = "\n".join(BOOK)
SYSTEM = "Follow the instruction in the message. Put your whole reply in the `text` field."


class Reply(BaseModel):
    text: str


def stand_in(slip: bool):
    """A stand-in model. With slip=True it changes the number 5 to 6 and forgets line 2."""
    def ask(prompt: str) -> str:
        lines = [ln for ln in prompt.splitlines() if ln.startswith("[")]
        if not lines:
            return BOOK[prompt.rsplit("\n\n", 1)[1]]
        out = [f"[{n}] {BOOK[ln.split('] ', 1)[1]]}" for n, ln in enumerate(lines, 1) if not (slip and n == 2)]
        return "\n".join(out).replace("5 per", "6 per") if slip else "\n".join(out)
    return ask


def local_model():
    if os.environ.get("LITERT_LLM_MODEL"):
        from ladygraph.llm import LiteRtLlmClient
        llm = LiteRtLlmClient(os.environ["LITERT_LLM_MODEL"], device=os.environ.get("LITERT_LLM_DEVICE", "cpu"))
        return "local (LiteRT)", lambda prompt: llm.complete_text(SYSTEM, prompt)
    return "local (stand-in)", stand_in(slip=True)


def claude_model():
    if os.environ.get("CLAUDE_GATEWAY_URL") and os.environ.get("CLAUDE_MODEL"):
        os.environ.setdefault("LITELLM_MASTER_KEY", "sk-anything")     # the same default as liteLLMExample/run_litellm.sh
        from ladygraph.llm import LlmConfig
        from ladygraph.llm.adk import create_client
        llm = create_client(LlmConfig(backend="litellm", model=os.environ["CLAUDE_MODEL"], api_base=os.environ["CLAUDE_GATEWAY_URL"],
                                      api_key_env="LITELLM_MASTER_KEY"))
        return f"gateway: {os.environ['CLAUDE_MODEL']}", lambda prompt: llm.complete(SYSTEM, prompt, Reply).text
    return "Claude (stand-in)", stand_in(slip=False)


config = AlignedConfig(source_language="Spanish", target_language="English", domain="policy text")
runs = {}
for name, ask in (local_model(), claude_model()):
    runs[name] = AlignedTranslator(ask, config).translate(PASSAGE)
    r = runs[name]
    print(f"{name}: numbered reply complete on first try: {r.first_try_ok} | lines asked again alone: {r.refilled}")

print()
names = list(runs)
for n, seg in enumerate(runs[names[0]].segments):
    print(f"[{n + 1}] original chars {seg.start}-{seg.start + seg.length}: {PASSAGE[seg.start:seg.start + seg.length]!r}")
    for name in names:
        print(f"    {name:22} {runs[name].translations[n]!r:42} numbers match: {runs[name].numbers_ok[n]}")
    same = len({runs[x].translations[n] for x in names}) == 1
    print(f"    {'the two agree' if same else 'the two DIFFER: read both against the original'}")

print("\nThe number check is the cheap guard. For a deeper check, hand both outputs to a checker (see hello_verify.py).")
