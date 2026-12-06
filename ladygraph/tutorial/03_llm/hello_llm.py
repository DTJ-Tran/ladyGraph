"""Hello world: talk to a model through one interface and get a typed answer back.

    PYTHONPATH=. python tutorial/03_llm/hello_llm.py                       # a scripted stand-in: no model, no network
    LITERT_LLM_MODEL=/path/to/gemma.litertlm PYTHONPATH=. python tutorial/03_llm/hello_llm.py   # a real model on this machine
    LITERT_LLM_DEVICE=gpu ...                                                               # the backend must match the model file (default cpu)

Every model in ladyGraph (Gemini, a LiteLLM gateway, a local LiteRT file) is used the same way:
    client.complete(system, prompt, Schema)   ->  an object of that Schema, already checked
"""
import os

from pydantic import BaseModel

from ladygraph.llm import FakeLlmClient, LiteRtLlmClient, LlmError


class Fact(BaseModel):                       # the shape of the answer we want
    topic: str
    limit_per_person: int


SYSTEM = "You read policy text and answer in the requested JSON shape."
TEXT = "A seminar may cost at most 2 million per person."

if os.environ.get("LITERT_LLM_MODEL"):       # a real model: the same calls below work unchanged
    llm = LiteRtLlmClient(os.environ["LITERT_LLM_MODEL"], device=os.environ.get("LITERT_LLM_DEVICE", "cpu"))
else:                                        # a stand-in that returns what we script, in order
    llm = FakeLlmClient([Fact(topic="seminar cost", limit_per_person=2_000_000), "At most 2 million per person."])

print("1. A typed answer: the client checks it against `Fact`, and retries or repairs when it does not fit.")
fact = llm.complete(SYSTEM, TEXT, Fact)
print("   ", fact)
print("    fields are real Python values:", type(fact.limit_per_person).__name__, fact.limit_per_person)

print("\n2. Plain text, for free-form answers such as a translation (the local client and the fake support it).")
print("   ", llm.complete_text("Answer in one sentence.", f"What does this say? {TEXT}"))

print("\n3. Every client counts its calls, so you can see what a step costs.")
print("    calls so far:", llm.usage.calls)

print("\n4. A failed call raises LlmError, so the caller decides what to do.")
broken = FakeLlmClient([LlmError("endpoint down")])
try:
    broken.complete(SYSTEM, TEXT, Fact)
except LlmError as error:
    print("    caught:", error)
