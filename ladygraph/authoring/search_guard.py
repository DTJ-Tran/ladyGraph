"""A minimal MCP server (stdlib JSON-RPC over stdio) with ONE tool, `search_term`. The privacy rule is enforced here, in code:
the query must be a term (few words, one line), so no sentence of the documents can leave. Every query is logged.
Usage (written into the harness's mcp config by the runner): python -m ladygraph.authoring.search_guard --env TAVILY_SEARCH_API --log queries.jsonl
The key is read from the environment variable named by --env; it is never written anywhere."""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

TOOL = {"name": "search_term", "description": "Web search for a PUBLIC term (a real-world name or standard term). The query must be the term "
        "only (a few words), optionally with one context word. Returns a short answer and source snippets.",
        "inputSchema": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]}}


def refusal(term: str, max_words: int, max_chars: int) -> str | None:
    t = " ".join(term.split())
    if "\n" in term or len(t.split()) > max_words or len(t) > max_chars:
        return f"REFUSED: the query must be the term only ({max_words} words, {max_chars} characters at most)."
    return None


def search(term: str, key: str, log: Path | None, max_words: int = 4, max_chars: int = 40) -> str:
    bad = refusal(term, max_words, max_chars)
    if bad:
        return bad
    query = " ".join(term.split())
    req = urllib.request.Request("https://api.tavily.com/search", json.dumps({"query": query, "max_results": 3, "include_answer": True}).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
        out = f"answer: {str(d.get('answer'))[:500]}\n" + "\n".join(f"- {x['url'][:70]}: {x['content'][:260]}" for x in d.get("results", [])[:3])
    except Exception as e:                                    # a failed search is a result, not a crash
        out = f"search error: {type(e).__name__}"
    if log:
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "query": query, "result_chars": len(out)}, ensure_ascii=False) + "\n")
    return out


def serve(env: str, log: Path | None, max_words: int, max_chars: int) -> None:
    def reply(m):
        meth, mid = m.get("method"), m.get("id")
        if meth == "initialize":
            return {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": m["params"].get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}}, "serverInfo": {"name": "search_guard", "version": "0.1"}}}
        if meth == "tools/list":
            return {"jsonrpc": "2.0", "id": mid, "result": {"tools": [TOOL]}}
        if meth == "tools/call":
            text = search(str(m["params"].get("arguments", {}).get("term", "")), os.environ.get(env, ""), log, max_words, max_chars)
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}]}}
        return {"jsonrpc": "2.0", "id": mid, "result": {}} if mid is not None else None
    for line in sys.stdin:
        if line.strip():
            out = reply(json.loads(line))
            if out:
                print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="TAVILY_SEARCH_API")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--max-words", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=40)
    a = ap.parse_args()
    serve(a.env, a.log, a.max_words, a.max_chars)
