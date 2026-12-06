# Hello world for DecisionLite: a decision model that runs on this machine (no server, no key, no cost).
#   PYTHONPATH=. python tutorial/11_decision/hello_decisionLite.py        (in an environment with the dependencies)
import os
import sys
from pathlib import Path

from ladygraph.decision.base import Option
from ladygraph.decision.decision_lite import DecisionLiteDecider

MODEL = Path(os.environ.get("EMBEDDING_MODEL_PATH") or Path(__file__).resolve().parents[2] / "embedding_model/embeddinggemma-2-text-270m.litertlm")    # parents[2] is utils/
if not MODEL.is_file():
    print(f"embedding model not found at {MODEL}; set EMBEDDING_MODEL_PATH to override", file=sys.stderr)
    raise SystemExit(2)

# DecisionLite reads English. (For Vietnamese, translate the text first: llm/translate.py.)
# Each option has a key you get back, and a description the model reads.
options = [
    Option("advance", "Cash advance limit for drivers on each trip"),
    Option("leave", "Annual leave days for employees"),
    Option("hospitality", "Monthly limit for entertaining customers"),
]

# `with` closes the model when we are done. Loading it takes a moment, so make one decider and reuse it.
with DecisionLiteDecider(MODEL) as decider:
    result = decider.pick(text="How much money can a driver take in advance?", options=options)
    print("winner       :", result.key)                      # None means "none of these options fit"
    print("best first   :", result.ranked())
    print("probabilities:", {k: round(p, 2) for k, p in result.probabilities.items()})

    # A question that none of the options answers: with allow_other (the default) the winner is None.
    result = decider.pick(text="What is the capital of France?", options=options)
    print("\noff topic    :", result.key, "| uncertain:", result.uncertain)

# Good to know: the FIRST pick with a new set of options takes a moment, because the model loads that set once.
# A search over many option sets should call decider.prepare([...]) first (see decision/decision_lite.py).
