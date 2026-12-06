"""Hello world: find labelled terms in text with a tagger, without asking a language model to write anything.

    PYTHONPATH=. python tutorial/06_ner/hello_ner.py                       # a scripted stand-in tagger
    GLINER_TFLITE=model.tflite GLINER_TOKENIZER=checkpoint_folder PYTHONPATH=. python tutorial/06_ner/hello_ner.py   # real GLiNER

A tagger (here GLiNER) is zero-shot: you name the labels ("organization", "money") and it marks the spans that fit, in milliseconds.
"""
import os

from ladygraph.ner import FakeSpanTagger, recognize_windowed, spans_to_candidates

LABELS = ["organization", "money"]
TEXT = "The Finance Office approves a seminar budget of 2 million per person."
LONG = TEXT + " Travel needs the approval of a manager and the Finance Office signs the form."

if os.environ.get("GLINER_TFLITE"):                  # the real model: the calls below are the same
    from ladygraph.ner.litert_gliner import LiteRtGliner
    tagger = LiteRtGliner(os.environ["GLINER_TFLITE"], tokenizer=os.environ["GLINER_TOKENIZER"],
                          device=os.environ.get("GLINER_DEVICE", "cpu"), local_files_only=True)
else:                                                # finds the phrases we script; takes at most 80 characters, like a fixed-size model
    tagger = FakeSpanTagger({"organization": ["Finance Office"], "money": ["2 million"]}, max_chars=80)

print("1. Tag a text: each span has a label, its text, its position and a score.")
spans = tagger.recognize([TEXT], LABELS, threshold=0.5)[0]
for s in spans:
    print(f"    {s.label:13} {s.text!r:18} chars {s.start}-{s.end}  score {s.score:.2f}   text[start:end] == span: {TEXT[s.start:s.end] == s.text}")

print("\n2. A model that takes a few words cannot read a long text, so it answers None for that text.")
print("    one call on a long text:", tagger.recognize([LONG], LABELS)[0])

print("\n3. Windows fix that: cut the text into overlapping word windows, tag each, move the spans back.")
for s in recognize_windowed(tagger, LONG, LABELS, size=8, overlap=2):
    print(f"    {s.label:13} {s.text!r:18} chars {s.start}-{s.end}")

print("\n4. Spans become candidates for the extractor: a label maps to an ontology type, the span is already a quote.")
for c in spans_to_candidates(spans, {"organization": "unit", "money": "rule"}, min_score=0.5):
    print("    ", c)
