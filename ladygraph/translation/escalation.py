"""Escalation: a cheap step first; stronger steps only for what the check rejects.

    steps = [Step("local", local_translate), Step("search", ask_bigger, before=look_up_unknown_terms), Step("big", big_translate)]
    outcome = escalate(source, steps, check, hint)

A step is a function `(source, hint) -> translation`. `before(source, problems)` may add to the hint first, for example the result of a term
search: the order "search first, then a bigger model" is the order of the steps. A later step's answer replaces the current one unless it has MORE
problems, so escalation never makes a result worse by the check's own count. A step that raises counts as an empty answer.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

log = logging.getLogger("ladygraph.translation.escalation")


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[str, str], str]
    before: Callable[[str, list[str]], str] | None = None     # (source, problems so far) -> text added to the hint


@dataclass
class Attempt:
    step: str
    text: str
    problems: list[str]


@dataclass
class Outcome:
    text: str
    problems: list[str]
    route: Literal["first", "escalated", "first_kept"]       # first: passed at once; escalated: a later step is kept; first_kept: none was better
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _run(step: Step, source: str, hint: str) -> str:
    try:
        return step.run(source, hint)
    except Exception as exc:                                  # a dead endpoint is an empty answer here; the check then reports it
        log.warning("step %s failed: %s", step.name, exc)
        return ""


def escalate(source: str, steps: list[Step], check: Callable[[str, str], list[str]], hint: str = "") -> Outcome:
    if not steps:
        raise ValueError("escalate needs at least one step")
    first = _run(steps[0], source, hint)
    best, best_problems = first, check(source, first)
    attempts = [Attempt(steps[0].name, first, list(best_problems))]
    route: Literal["first", "escalated", "first_kept"] = "first"
    for step in steps[1:]:
        if not best_problems:
            break
        extra = step.before(source, best_problems) if step.before else ""
        text = _run(step, source, hint + (f"\n\n{extra}" if extra else ""))
        problems = check(source, text)
        attempts.append(Attempt(step.name, text, list(problems)))
        if text.strip() and len(problems) <= len(best_problems):
            best, best_problems, route = text, problems, "escalated"
        elif route == "first":
            route = "first_kept"
    return Outcome(best, best_problems, route, attempts)
