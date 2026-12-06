"""Span tagging: the interface a concept extractor can be built on, apart from the LLM.

An `LlmOkfExtractor` asks a model for concepts and quotes. A tagger finds spans of text and labels them, with a score, and costs a
small model run instead of a generation. The pieces:

    SpanTagger          the Protocol: texts and labels in, spans (character offsets, label, score) out
    recognize_all       gives a tagger more labels than one call can carry, and merges the answers
    recognize_windowed  gives a tagger text longer than it can take: overlapping word windows, spans moved back and merged
    merge_spans         one set of non-clashing spans from several lists
    spans_to_candidates spans -> the candidates `LlmOkfExtractor` grounds (word, type, description, quote), through a label -> type map
    FakeSpanTagger      for tests
    ner.litert_gliner   `LiteRtGliner`: GLiNER as a LiteRT model on this machine (imports its heavy dependencies only when used)

Nothing here imports a model SDK, so `ladygraph.ner` imports anywhere. The adapters are in their own modules.
"""
from ladygraph.ner.base import NerError, Span, SpanTagger
from ladygraph.ner.candidates import spans_to_candidates
from ladygraph.ner.fake import FakeSpanTagger
from ladygraph.ner.labels import arecognize_all, merge_spans, recognize_all
from ladygraph.ner.windows import recognize_windowed, word_windows

__all__ = ["NerError", "Span", "SpanTagger", "FakeSpanTagger", "arecognize_all", "merge_spans", "recognize_all", "recognize_windowed", "spans_to_candidates", "word_windows"]
