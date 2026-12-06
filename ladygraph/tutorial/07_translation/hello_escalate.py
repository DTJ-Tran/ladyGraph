"""Hello world: try a cheap step first, and call a stronger one only when a check says the answer is bad.

    PYTHONPATH=. python tutorial/07_translation/hello_escalate.py

Escalation is a list of steps and a check. A later step's answer replaces the current one only if it has no MORE problems,
so escalating can never make a result worse by the check's own count.
"""
from ladygraph.translation import Step, escalate, make_check

SOURCE = "El límite es 5 por persona."
check = make_check()                                    # an empty answer, or numbers that differ from the source's

small = Step("small model", lambda source, hint: "The limit is 6 per person.")      # slips on the number
big = Step("big model", lambda source, hint: "The limit is 5 per person.")           # gets it right


def show(title, outcome):
    print(f"{title}\n   route: {outcome.route:10} text: {outcome.text!r}   problems: {outcome.problems or 'none'}")
    print("   steps tried:", [(a.step, len(a.problems)) for a in outcome.attempts], "\n")


show("1. The small model is wrong, so the big one is asked:", escalate(SOURCE, [small, big], check))

fine = Step("small model", lambda source, hint: "The limit is 5 per person.")
show("2. The small model is right: the big one is never called.", escalate(SOURCE, [fine, big], check))

silent = Step("big model", lambda source, hint: "")                                   # a stronger step that returns nothing
show("3. A stronger step that does no better is not kept.", escalate(SOURCE, [small, silent], check))

print("4. A step can add to the hint first, for example a term search for a name the small model got wrong.")
seen = []
search = Step("big model + search", lambda source, hint: seen.append(hint) or "The limit is 5 per person.",
              before=lambda source, problems: "Term found by search: 'por persona' = 'per person'.")
escalate(SOURCE, [small, search], check, hint="Glossary: límite = limit")
print("   the big step received this hint:", repr(seen[0]))
