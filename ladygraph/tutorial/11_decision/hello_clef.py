# Needs CLEF_URL, the base URL of your Clef endpoint (see .env.example and the README).
#   PYTHONPATH=. python tutorial/11_decision/hello_clef.py
from ladygraph.decision.system_one import SystemOneDecider
from ladygraph.decision.base import Option
from envcheck import require_env

CLEF_URL = require_env("CLEF_URL", "the base URL of your Clef endpoint")
decider = SystemOneDecider(base_url=CLEF_URL)

options = [
    Option("one","1"),
    Option("2","2"),
    Option("3","3"),
]
pick_res = decider.pick(text="what is 1 + 1 equal to",options=options)
query = "how much likely a ball will smash the floor when drop the ball from 0.5ft height, if the floor is made from ceramic while the ball made from plastic"
texts = ["yes very likely", "not so much", "never"]
score = decider.score(query=query, texts=texts)
decider.close()
print(score)