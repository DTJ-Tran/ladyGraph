# Hello world for the LLM judge, with Gemma running on Modal (your own endpoint, set in GEMMA_URL; no Google account needed).
#   PYTHONPATH=. python tutorial/11_decision/hello_llm_judge_gemma.py        (in an environment with the dependencies)
#
# What a judge is: you give it a text and some options, and an LLM rates how well the text fits each option
# (0 to 10). The judge turns the ratings into probabilities, with a "none of these" answer, so it behaves like
# every other decider (DecisionLite, Clef) and the search can swap one for another.
import requests

from ladygraph.decision.base import Option
from ladygraph.decision.llm_judge import LlmJudgeDecider
from ladygraph.llm import LlmConfig
from ladygraph.llm.adk import create_client
from envcheck import require_env

GEMMA_URL = require_env("GEMMA_URL", "the base URL of your Gemma endpoint")
requests.get(GEMMA_URL + "/health", timeout=300)      # wakes the Modal server if it was asleep (can take minutes)

# Step 1: an LLM client. backend="litellm" is for any OpenAI-compatible server, like this one.
llm = create_client(LlmConfig(backend="litellm", model="google/gemma-4-E4B-it", api_base=GEMMA_URL + "/v1",
                              temperature=0.0, timeout_s=300))

# Step 2: wrap it in a judge. Nothing else changes from here on, whichever LLM is behind it.
judge = LlmJudgeDecider(llm)

# The judge reads English. Each option has a key you get back, and a description the model reads.
options = [
    Option("advance", "Cash advance limit for drivers on each trip"),
    Option("leave", "Annual leave days for employees"),
    Option("hospitality", "Monthly limit for entertaining customers"),
]

# pick: which option does this text belong to? (None means "none of these")
result = judge.pick("How much money can a driver take in advance?", options)
print("winner :", result.key)
print("probs  :", {k: round(p, 2) for k, p in result.probabilities.items()})
print("off topic:", judge.pick("What is the capital of France?", options).key)

# score: how well does each text answer the question? One number from 0 to 1 per text, in the same order.
texts = ["Drivers may take a cash advance of up to 5 million VND per trip.", "Employees get 12 days of annual leave."]
print("scores :", judge.score("How much can a driver take in advance?", texts))
print("LLM calls:", llm.usage.calls)
