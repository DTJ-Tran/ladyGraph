"""Hello world: a second model checks a translation and reports what is wrong.

    PYTHONPATH=. python tutorial/07_translation/hello_verify.py

The checker is any LlmClient. Through a gateway it can be a hosted model such as Claude. Its verdict is a REPORT: it never edits a
translation and never marks anything verified. What to do with a "major" verdict is your choice (escalate, or send to a person).
"""
from ladygraph.llm import FakeLlmClient
from ladygraph.translation import LlmVerifier, verifier_check

PAIRS = [("c1", "El límite es 5 por persona.", "The limit is 6 per person."),
         ("c2", "La Oficina A aprueba el gasto.", "Office A approves the expense.")]


def scripted_verdicts(system, prompt, schema):
    """Stands in for the checking model. The second verdict copies the WRONG source start, as a confused model might."""
    return schema.model_validate({"verdicts": [
        {"source_start": "El límite es 5 por persona.", "verdict": "major",
         "errors": [{"type": "number_dropped_or_changed", "source": "5", "translation": "6", "correct": "5"}]},
        {"source_start": "El límite es 5 por persona.", "verdict": "ok"}]})


def checker():
    return LlmVerifier(FakeLlmClient([scripted_verdicts]), source_language="Spanish", target_language="English", domain="policy text")


print("1. Verdicts, one per pair, in order:")
for verdict in checker().verify(PAIRS):
    print(f"   {verdict.id}: {verdict.verdict}")
    for e in verdict.errors:
        print(f"       {e.type}: the source says {e.source!r}, the translation says {e.translation!r}, it should be {e.correct!r}")
print("   c2 is 'unchecked' (see the warning above): its verdict did not repeat c2's own opening words, so it was attached to the")
print("   wrong item, and a verdict that cannot be tied to its item is never trusted.")

print("\n2. A verdict becomes a check that an escalation can use: a 'major' verdict is its list of problems.")
print("   ", verifier_check(checker())(PAIRS[0][1], PAIRS[0][2]))
