"""Hello world: a search tool that cannot leak a sentence of your documents.

    PYTHONPATH=. python tutorial/13_authoring/hello_search_guard.py

The agent may look up PUBLIC terms on the web, but a query is only allowed to be a term (a few words, one line). The rule is
enforced in code, not in the prompt, so a model that wants to paste a whole passage into a search simply gets "REFUSED".
In real use an accepted query is sent to Tavily (api.tavily.com, key from TAVILY_SEARCH_API), which is a network call. This demo only
runs the guard and a query it refuses, so it makes no network call.
"""
from ladygraph.authoring.search_guard import TOOL, refusal, search

print("The agent gets exactly one tool:", TOOL["name"], "-", TOOL["description"][:60] + "...")

QUERIES = ["KPI", "Hội Đồng Rủi Ro", "chỉ số (KPI)",                  # Vietnamese source terms: short, no document text
           "hạn mức chi tiếp khách tối đa 2 triệu mỗi người và do phòng kế toán duyệt",
           "dòng một\ndòng hai"]
print("\nWhat the guard says (4 words and 40 characters at most, one line):")
for q in QUERIES:
    print(f"   {q[:52]!r:56} -> {refusal(q, max_words=4, max_chars=40) or 'accepted'}")

print("\nA refused query never reaches the search provider, and the key is not even read:")
print("   ", search(QUERIES[3], key="not-a-real-key", log=None))
print("\nAn accepted query would be sent and logged (one JSON line per query). The log is how `high` confidence gets earned:")
print("a claim of `high` only stays if the term appears in a logged query, or the documents spell it out.")
