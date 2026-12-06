"""LiteLLM proxy callback: one JSON line per model call in logs/proxy_calls.jsonl (time, alias, latency, tokens, finish reason, tool calls, short text).
Lets us watch what the Claude Code harness asks the engine and what it gets back. Text is cut to 300 characters; the model's reasoning text goes to logs/reasoning.jsonl."""
import json, time
from pathlib import Path
from litellm.integrations.custom_logger import CustomLogger
OUT = Path(__file__).parent / "logs" / "proxy_calls.jsonl"
REASON = Path(__file__).parent / "logs" / "reasoning.jsonl"

class Trace(CustomLogger):
    def _write(self, kind, kwargs, resp, start, end):
        try:
            msg = (getattr(resp, "choices", None) or [None])[0]
            m = getattr(msg, "message", None)
            u = getattr(resp, "usage", None)
            reasoning = getattr(m, "reasoning_content", None) or (getattr(m, "provider_specific_fields", None) or {}).get("reasoning_content") or ""
            if reasoning:    # the model's hidden thinking, kept in its own file (full text up to 8,000 characters) so we can read what it deliberates about
                with REASON.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "model": kwargs.get("model"), "out_tok": getattr(u, "completion_tokens", None),
                                        "reasoning_chars": len(reasoning), "prompt_start": str((kwargs.get("messages") or [{}])[-1].get("content"))[:160], "reasoning": reasoning[:8000]}, ensure_ascii=False) + "\n")
            row = {"t": time.strftime("%H:%M:%S"), "reasoning_chars": len(reasoning), "kind": kind, "model": kwargs.get("model"), "sec": round((end - start).total_seconds(), 1),
                   "in_tok": getattr(u, "prompt_tokens", None), "out_tok": getattr(u, "completion_tokens", None), "finish": getattr(msg, "finish_reason", None),
                   "tool_calls": [t.function.name + ":" + (t.function.arguments or "")[:120] for t in (getattr(m, "tool_calls", None) or [])],
                   "text": (getattr(m, "content", None) or "")[:300], "n_msgs": len(kwargs.get("messages") or [])}
            if kind == "failure": row["error"] = str(kwargs.get("exception"))[:200]
            with OUT.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as e:
            with OUT.open("a", encoding="utf-8") as f: f.write(json.dumps({"trace_error": str(e)[:200]}) + "\n")
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time): self._write("ok", kwargs, response_obj, start_time, end_time)
    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time): self._write("failure", kwargs, response_obj, start_time, end_time)

proxy_trace = Trace()
