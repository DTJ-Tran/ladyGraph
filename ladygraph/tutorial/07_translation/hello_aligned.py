"""Hello world: translate a passage so that every translated line still points at its original line.

    PYTHONPATH=. python tutorial/07_translation/hello_aligned.py                     # a toy translator that forgets a line
    LITERT_LLM_MODEL=/path/gemma.litertlm PYTHONPATH=. python tutorial/07_translation/hello_aligned.py   # a real local model
    LITERT_LLM_DEVICE=gpu ...                                                  # the backend must match the model file (default cpu)

Why: a tagger works in one language, but evidence must be words of the ORIGINAL text. So we cut the original into lines with their
positions, translate them as numbered lines, and keep the numbering: line 2 of the translation is line 2 of the original.
"""
import os

from ladygraph.translation import AlignedConfig, AlignedTranslator, numbers_match

BOOK = {"El límite es 5 por persona.": "The limit is 5 per person.",
        "La Oficina A aprueba.": "Office A approves.",
        "Se permite un 10% más.": "A 10% extra is allowed."}
PASSAGE = "\n".join(BOOK)


def toy_model(prompt: str) -> str:
    """Pretends to be a model: it answers a numbered request but forgets line 2, and answers a single line correctly."""
    lines = [ln for ln in prompt.splitlines() if ln.startswith("[")]
    if lines:
        return "\n".join(f"[{n}] {BOOK[ln.split('] ', 1)[1]]}" for n, ln in enumerate(lines, 1) if n != 2)
    return BOOK[prompt.rsplit("\n\n", 1)[1]]


if os.environ.get("LITERT_LLM_MODEL"):
    from ladygraph.llm import LiteRtLlmClient
    client = LiteRtLlmClient(os.environ["LITERT_LLM_MODEL"], device=os.environ.get("LITERT_LLM_DEVICE", "cpu"))
    ask = lambda prompt: client.complete_text("Follow the instruction in the message.", prompt)
else:
    ask = toy_model

config = AlignedConfig(source_language="Spanish", target_language="English", domain="policy text")   # the wording is data
result = AlignedTranslator(ask, config).translate(PASSAGE)

print("The numbered reply was complete on the first try:", result.first_try_ok, "| lines translated again one by one:", result.refilled)
print()
for n, (seg, english, ok) in enumerate(zip(result.segments, result.translations, result.numbers_ok), 1):
    print(f"[{n}] original  chars {seg.start:>2}-{seg.start + seg.length:<2} {PASSAGE[seg.start:seg.start + seg.length]!r}")
    print(f"    English   {english!r}    numbers match the original: {ok}")

print("\nThe offsets index the passage as ladyGraph reads it, so an original span found through line n can become evidence.")
print("A changed number is the error that matters most in a rule:", numbers_match("limit 5", "limit 6"), "(5 became 6)")
