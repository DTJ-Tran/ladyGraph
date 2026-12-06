"""Live view of what the agent does while `build` runs: its tool calls, its words and (with `--trace`) its thinking and tool results.

The runner reads Claude Code's `stream-json` output line by line. `Tracer` turns each event into short lines on stderr, so the terminal
shows progress instead of a blank screen, and stdout keeps only the final summary. The full raw log is still written to harness.jsonl.
Levels: "quiet" prints nothing, "actions" (the default) prints each tool call and the agent's text, "full" adds thinking and tool results.
"""
import json
import sys
import time
from pathlib import Path
from typing import Callable, TextIO

LEVELS = ("quiet", "actions", "full")


def _cut(text: object, width: int) -> str:
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= width else one_line[:width - 1] + "…"


def _shown_path(path: str, workdir: Path | None) -> str:
    """A file inside the agent's work folder is shown relative to it ("candidates.txt"); any other file shows its full path."""
    if workdir is not None:
        try:
            return str(Path(path).resolve().relative_to(workdir.resolve()))
        except ValueError:
            pass
    return path


def _describe_call(name: str, args: dict, workdir: Path | None = None) -> str:
    """One readable line for a tool call: a search shows its term, a file tool shows its path, a lexicon edit shows the entry count."""
    if name.endswith("search_term"):
        return f"search the web for {args.get('term')!r}"
    path = _shown_path(str(args.get("file_path", "")), workdir) if workdir is not None else str(args.get("file_path", "")).rsplit("/", 1)[-1]
    if name == "Edit":
        added = str(args.get("new_string", "")).count("\n    en:")
        return f"edit {path}" + (f" (+{added} entries)" if added else "")
    return f"{name.lower()} {path}".strip()


def lines_for(event: dict, level: str = "actions", width: int = 110, workdir: Path | None = None) -> list[str]:
    """The lines to show for one stream-json event (pure: no printing, no clock). Empty when the event has nothing to show."""
    kind, out = event.get("type"), []
    if kind == "system" and event.get("subtype") == "init":
        out.append(f"agent started: model {event.get('model')}, tools {', '.join(event.get('tools') or [])}")
    elif kind == "assistant":
        for block in (event.get("message") or {}).get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                out.append("-> " + _describe_call(block.get("name", "?"), block.get("input") or {}, workdir))
            elif block.get("type") == "text" and block.get("text", "").strip():
                out.append("   says: " + _cut(block["text"], width))
            elif block.get("type") == "thinking" and level == "full" and block.get("thinking", "").strip():
                out.append("   thinks: " + _cut(block["thinking"], width))
    elif kind == "user" and level == "full":
        for block in (event.get("message") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                out.append("   result: " + _cut(block.get("content"), width))
    elif kind == "result":
        out.append(f"agent finished: {event.get('num_turns')} turns, {(event.get('duration_ms') or 0) / 1000:.0f} s")
    return out


class Tracer:
    """`on_event` for ClaudeCodeRunner. Prints lines_for(event) to `stream` with the seconds since the start."""

    def __init__(self, level: str = "actions", stream: TextIO | None = None, workdir: Path | None = None):
        if level not in LEVELS:
            raise ValueError(f"trace level must be one of {LEVELS}, got {level!r}")
        self.level, self.stream, self.started, self.workdir = level, stream or sys.stderr, time.time(), workdir

    def __call__(self, event: dict) -> None:
        if self.level == "quiet":
            return
        for line in lines_for(event, self.level, workdir=self.workdir):
            print(f"[{time.time() - self.started:5.0f}s] {line}", file=self.stream, flush=True)

    def note(self, message: str) -> None:
        """A line of our own (not from the agent), such as which gateway is being used."""
        if self.level != "quiet":
            print(f"[{time.time() - self.started:5.0f}s] {message}", file=self.stream, flush=True)


WORK_FILES = (("candidates.txt", "the terms to decide, found in your passages"),
              ("document_chunks.txt", "your passages, for context"),
              ("lexicon_out.yaml", "the agent's answer: it adds one entry per term here"),
              ("search_queries.jsonl", "the web searches it made, if search is on"),
              ("harness.jsonl", "the raw log of this run"))


def work_folder_intro(workdir: Path) -> list[str]:
    """What the lines below refer to: the agent runs INSIDE this folder, and these are the files it reads and writes."""
    width = max(len(name) for name, _ in WORK_FILES)
    return [f"the agent works in this folder: {workdir.resolve()}"] + [f"  {name:<{width}}  {role}" for name, role in WORK_FILES]


def parse_line(line: str) -> dict | None:
    """One line of the harness log as an event, or None for a line that is not JSON."""
    if not line.startswith("{"):
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


Callback = Callable[[dict], None]
