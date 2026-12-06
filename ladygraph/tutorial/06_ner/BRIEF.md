# Lesson 6: finding terms with a tagger (NER)

**What it is for:** asking a language model to read a document and list its concepts is slow. A *tagger* such as GLiNER is a small model that only marks spans of text, and it does it in milliseconds. You name the labels you care about ("organization", "money", "performance indicator") and it marks the spans that fit, with no training and no generation. The `ner` module wraps that behind one interface, so a tagger can drive a concept extractor.

**What you learn:** tag a text, see why a fixed-size model needs word windows for long text, and turn spans into candidates the extractor can ground.

**Needs:** nothing. It runs with a stand-in tagger. Set `GLINER_TFLITE` and `GLINER_TOKENIZER` to run it on the real model.

## Files

| file | lines | what it does |
|---|---|---|
| `hello_ner.py` | 37 | four steps: tag a text, show that a long text gets `None` from a fixed-size model, fix that with windows, and convert spans to candidates. |

## Run it

```bash
PYTHONPATH=. python tutorial/06_ner/hello_ner.py
GLINER_TFLITE=model.tflite GLINER_TOKENIZER=checkpoint_folder GLINER_DEVICE=gpu PYTHONPATH=. python tutorial/06_ner/hello_ner.py
```

## Good to know

- On the real model the same steps run, and the scores and some spans differ: a small tagger also marks generic words (it tagged "seminar budget" as money). A tagger finds candidate terms, it does not judge them.
- The converted model reads about 15 words at a time, which is why windows exist. It loads in about 8 s, mostly compiling for the GPU.
