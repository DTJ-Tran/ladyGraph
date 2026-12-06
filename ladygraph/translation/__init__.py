"""Translating a passage so that what is found in the translation can still be pointed at in the original.

Three parts, each usable alone:
  aligned     cut a passage into segments with offsets, translate them as numbered lines, map back by number (`AlignedTranslator`)
  escalation  try a cheap step, check it, and fall back to stronger steps only when the check fails (`escalate`)
  verify      a second model reads (source, translation) pairs and reports errors (`LlmVerifier`)
None of them imports a model SDK: a model is passed in as a function or an `LlmClient`. The wording is data (`AlignedConfig`).
"""
from ladygraph.translation.aligned import AlignedConfig, AlignedTranslator, Segment, numbers_match, parse_numbered, segments
from ladygraph.translation.checks import make_check
from ladygraph.translation.escalation import Attempt, Outcome, Step, escalate
from ladygraph.translation.hints import term_hint
from ladygraph.translation.verify import LlmVerifier, Verdict, Verifier, verifier_check

__all__ = ["AlignedConfig", "AlignedTranslator", "Attempt", "LlmVerifier", "Outcome", "Segment", "Step", "Verdict", "Verifier", "escalate",
           "make_check", "numbers_match", "parse_numbered", "segments", "term_hint", "verifier_check"]
