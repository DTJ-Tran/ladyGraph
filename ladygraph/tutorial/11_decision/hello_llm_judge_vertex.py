# Hello world for the LLM judge, with Gemini on Google Vertex AI.
#   PYTHONPATH=. python tutorial/11_decision/hello_llm_judge_vertex.py       (in an environment with the dependencies)
#
# What a judge is: you give it a text and some options, and an LLM rates how well the text fits each option
# (0 to 10). The judge turns the ratings into probabilities, with a "none of these" answer, so it behaves like
# every other decider (DecisionLite, Clef) and the search can swap one for another.
#
# Sign-in: with only `project` and `location` set, it uses YOUR Google login (run `gcloud auth application-default
# login` once). For a service account add auth="service_account" and service_account_file="path/to/key.json".
from ladygraph.decision.base import Option
from ladygraph.decision.llm_judge import LlmJudgeDecider
from ladygraph.llm import LlmConfig
from ladygraph.llm.adk import create_client
from envcheck import require_env

VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")

# Step 1: an LLM client. backend="gemini" is Google's models. Temperature 0 keeps the ratings steady.
llm = create_client(LlmConfig(backend="gemini", model="gemini-3.8-flash", project=VERTEX_PROJECT,
                              location="global", temperature=0.0))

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
print("LLM calls:", llm.usage.calls, "| thinking tokens:", llm.usage.thought_tokens)    # Gemini may spend tokens thinking
