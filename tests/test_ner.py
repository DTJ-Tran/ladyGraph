"""Span tagging: the helpers, the fake, the candidates, and LiteRtGliner's logic through a fake encoder and runtime (no model file).
The last test runs the real GLiNER .tflite against the PyTorch model when GLINER_TFLITE and GLINER_TOKENIZER name them."""
import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

from ladygraph.ner import (FakeSpanTagger, NerError, Span, arecognize_all, merge_spans, recognize_all, recognize_windowed, spans_to_candidates,
                           word_windows)
from ladygraph.ner.litert_gliner import Encoded, LiteRtGliner, decode_spans


def span(start, end, label="org", score=0.9, text=None):
    return Span(start, end, text or "x" * (end - start), label, score)


# ---------- helpers ----------

def test_a_span_needs_a_positive_length():
    with pytest.raises(ValueError):
        Span(3, 3, "", "org", 0.9)


def test_merge_keeps_the_best_of_clashing_spans_and_every_disjoint_one():
    a, b, c = span(0, 5, "org", 0.9), span(0, 5, "person", 0.6), span(3, 8, "org", 0.8)
    kept = merge_spans([[a, b], [c, span(10, 12, "org", 0.5)]])
    assert [(s.start, s.end, s.label) for s in kept] == [(0, 5, "org"), (10, 12, "org")]          # same span: higher score; overlap: higher score
    nested = merge_spans([[span(0, 10, "org", 0.9), span(2, 5, "person", 0.8)]], flat=False)
    assert len(nested) == 2                                                                        # nested is allowed when not flat
    assert len(merge_spans([[span(0, 10, "org", 0.9), span(2, 5, "person", 0.8)]], flat=True)) == 1


def test_recognize_all_splits_the_labels_to_what_one_call_carries_and_merges():
    tagger = FakeSpanTagger({"org": ["Acme"], "person": ["Ann"], "place": ["Hue"], "date": ["2026"], "money": ["5 dong"]}, labels_per_call=2)
    text = "Ann of Acme paid 5 dong in Hue in 2026"
    (spans,) = recognize_all(tagger, [text], ["org", "person", "place", "date", "money"])
    assert [(s.text, s.label) for s in spans] == [("Ann", "person"), ("Acme", "org"), ("5 dong", "money"), ("Hue", "place"), ("2026", "date")]
    assert [len(c["labels"]) for c in tagger.calls] == [2, 2, 1]
    with pytest.raises(NerError, match="2 labels per call"):
        tagger.recognize([text], ["org", "person", "place"])


def test_a_text_one_group_could_not_take_is_none_in_the_merged_answer():
    tagger = FakeSpanTagger({"org": ["Acme"], "person": ["Ann"]}, labels_per_call=1, max_chars=12)
    out = recognize_all(tagger, ["Ann at Acme", "Ann works at Acme Corp"], ["org", "person"])
    assert out[0] is not None and len(out[0]) == 2 and out[1] is None


def test_the_async_version_gives_the_same_answer():
    tagger = FakeSpanTagger({"org": ["Acme"], "person": ["Ann"]}, labels_per_call=1)
    assert asyncio.run(arecognize_all(tagger, ["Ann at Acme"], ["org", "person"])) == recognize_all(tagger, ["Ann at Acme"], ["org", "person"])


def test_candidates_map_labels_to_types_dedupe_and_skip():
    spans = [span(0, 4, "org", 0.9, "Acme"), span(10, 14, "org", 0.7, "acme"), span(20, 23, "person", 0.95, "Ann"), span(30, 33, "color", 0.9, "red"),
             span(40, 43, "org", 0.2, "Foo")]
    got = spans_to_candidates(spans, {"org": "Body", "person": "Person"}, min_score=0.5)
    assert got == [{"word": "Acme", "type": "Body", "description": "org: Acme", "quote": "Acme"},
                   {"word": "Ann", "type": "Person", "description": "person: Ann", "quote": "Ann"}]
    assert spans_to_candidates(spans[:1], {"org": "Body"}, describe=lambda s: "A unit.")[0]["description"] == "A unit."


def test_word_windows_overlap_and_carry_their_character_offsets():
    text = "one two three four five six seven"
    windows = word_windows(text, 3, overlap=1)
    assert [w for _, w in windows] == ["one two three", "three four five", "five six seven"]
    assert all(text[o:o + len(w)] == w for o, w in windows)
    assert word_windows("", 3) == [] and word_windows("solo", 3) == [(0, "solo")]
    with pytest.raises(ValueError):
        word_windows(text, 2, overlap=2)


def test_long_text_is_tagged_in_windows_and_the_spans_land_in_the_full_text():
    text = "Ann works for Acme and later for Beta Corp in Hue during 2026"
    tagger = FakeSpanTagger({"person": ["Ann"], "org": ["Acme", "Beta Corp"], "place": ["Hue"], "date": ["2026"]}, max_chars=30)
    spans = recognize_windowed(tagger, text, ["person", "org", "place", "date"], size=6, overlap=2)
    assert all(text[s.start:s.end] == s.text for s in spans)                                        # offsets are in the full text
    assert [(s.text, s.label) for s in spans] == [("Ann", "person"), ("Acme", "org"), ("Beta Corp", "org"), ("Hue", "place"), ("2026", "date")]
    assert len({(s.start, s.end) for s in spans}) == len(spans)                                    # a name in two overlapping windows is kept once


def test_a_window_the_tagger_cannot_take_is_halved_and_a_hopeless_word_is_dropped():
    tagger = FakeSpanTagger({"org": ["Acme"]}, max_chars=10)
    text = "Acme pays supercalifragilistic Acme"
    spans = recognize_windowed(tagger, text, ["org"], size=4, overlap=1)
    assert [(s.start, s.text) for s in spans] == [(0, "Acme"), (31, "Acme")]                       # the 20-letter word could never fit and is skipped
    assert recognize_windowed(tagger, "   ", ["org"]) == []


# ---------- LiteRtGliner with a fake encoder and runtime ----------

MAX_WIDTH, B, L, W, C = 3, 2, 10, 5, 3


class FakeEncoder:
    max_width, pad_id = MAX_WIDTH, 0

    def encode(self, texts, labels):
        words = [[(m.start(), m.end()) for m in __import__("re").finditer(r"\S+", t)] for t in texts]
        n, length = len(texts), max(len(w) for w in words) + 2          # two special tokens, as a real tokenizer adds
        arrays = {"input_ids": np.ones((n, length), dtype=np.int64), "attention_mask": np.ones((n, length), dtype=np.int64),
                  "words_mask": np.ones((n, length), dtype=np.int64), "text_lengths": np.array([[len(w)] for w in words]),
                  "span_idx": np.zeros((n, max(len(w) for w in words) * MAX_WIDTH, 2), dtype=np.int64),
                  "span_mask": np.ones((n, max(len(w) for w in words) * MAX_WIDTH), dtype=bool)}
        return Encoded(arrays, [len(w) for w in words], list(texts), [[s for s, _ in w] for w in words], [[e for _, e in w] for w in words])


class FakeRuntime:
    batch, subwords, words, label_slots = B, L, W, C

    def __init__(self, scores):
        self.scores, self.runs = scores, []          # scores: text -> [(first word, width, label index, logit)]

    def run(self, fixed):
        self.runs.append({k: v.shape for k, v in fixed.items()})
        logits = np.full((B, W, MAX_WIDTH, C), -10.0, dtype=np.float32)
        for row, key in enumerate(self.rows):
            for w, width, c, value in self.scores.get(key, []):
                logits[row, w, width, c] = value
        return logits


class Spy(FakeEncoder):
    """Remembers which texts reached the runtime, in batch order, so the runtime can find its scores."""
    def __init__(self, runtime):
        self.runtime = runtime

    def encode(self, texts, labels):
        self.runtime.rows = list(texts)
        return super().encode(texts, labels)


def tagger(scores):
    rt = FakeRuntime(scores)
    return LiteRtGliner("unused.tflite", runtime=rt, encoder=Spy(rt)), rt


def test_word_spans_become_character_spans_of_the_text_as_passed():
    t, _ = tagger({"Acme pays Ann Lee": [(0, 0, 0, 5.0), (2, 1, 1, 5.0)]})
    (spans,) = t.recognize(["Acme pays Ann Lee"], ["org", "person"])
    assert [(s.start, s.end, s.text, s.label) for s in spans] == [(0, 4, "Acme", "org"), (10, 17, "Ann Lee", "person")]
    assert all(0.99 < s.score <= 1.0 for s in spans) and t.labels_per_call == C and t.max_words == W and t.batch_size == B and t.max_subwords == L


def test_the_threshold_filters_by_score():
    t, _ = tagger({"Acme pays": [(0, 0, 0, 0.5)]})                                   # sigmoid(0.5) = 0.62
    assert t.recognize(["Acme pays"], ["org"], threshold=0.5)[0][0].text == "Acme"
    assert t.recognize(["Acme pays"], ["org"], threshold=0.7) == [[]]


def test_empty_texts_get_no_spans_and_never_shift_the_others():
    t, rt = tagger({"Acme pays": [(0, 0, 0, 5.0)], "Ann Lee": [(0, 1, 0, 5.0)]})
    out = t.recognize(["", "Acme pays", "   ", "Ann Lee"], ["org"])
    assert out[0] == [] and out[2] == [] and out[1][0].text == "Acme" and out[3][0].text == "Ann Lee"
    assert len(rt.runs) == 1                                                          # the two real texts went in one batch


def test_a_text_that_does_not_fit_is_none_and_only_that_text():
    t, rt = tagger({"Acme pays": [(0, 0, 0, 5.0)]})
    long = "one two three four five six seven"                                       # 7 words > 5 words
    out = t.recognize(["Acme pays", long], ["org"])
    assert out[0][0].text == "Acme" and out[1] is None
    assert len(rt.runs) == 1                                                          # the short one was re-run alone; the long one never reached it


def test_texts_are_run_in_batches_of_the_fixed_size_and_padded_to_it():
    t, rt = tagger({})
    t.recognize(["a b", "c d", "e f", "g h", "i j"], ["org"])
    assert len(rt.runs) == 3
    assert all(s["input_ids"] == (B, L) and s["span_idx"] == (B, W * MAX_WIDTH, 2) and s["text_lengths"] == (B, 1) for s in rt.runs)


def test_more_labels_than_slots_is_an_error_and_no_labels_gives_empty_answers():
    t, _ = tagger({})
    with pytest.raises(NerError, match="3 label slots"):
        t.recognize(["a b"], ["l1", "l2", "l3", "l4"])
    assert t.recognize(["a b", "c"], []) == [[], []]


def test_overlapping_spans_clash_when_flat_and_nest_when_not():
    logits = np.full((W, MAX_WIDTH, C), -10.0, dtype=np.float32)
    logits[0, 2, 0], logits[1, 0, 1] = 5.0, 4.0                                      # words 0-2 as label 0; word 1 alone as label 1
    assert [(s, e, c) for s, e, c, _ in decode_spans(logits, 4, 2, 0.5, flat=True)] == [(0, 2, 0)]
    assert [(s, e, c) for s, e, c, _ in decode_spans(logits, 4, 2, 0.5, flat=False)] == [(0, 2, 0), (1, 1, 1)]
    assert decode_spans(logits, 4, 2, 0.5, flat=True)[0][3] > 0.99


def test_arecognize_runs_the_same_call_in_a_thread():
    t, _ = tagger({"Acme pays": [(0, 0, 0, 5.0)]})
    assert asyncio.run(t.arecognize(["Acme pays"], ["org"]))[0][0].text == "Acme"


# ---------- TokenizersEncoder: GLiNER's input preparation without torch ----------

def tiny_encoder(**config):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, processors
    from ladygraph.ner.tokenizers_encoder import TokenizersEncoder
    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "<<ENT>>": 4, "<<SEP>>": 5, "org": 6, "date": 7, "Acme": 8, "pays": 9, "Ann": 10, "Lee": 11,
             "Plan-based": 12, "(": 13, "x": 14}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    cfg = {"max_width": 3, "max_len": 5, "ent_token": "<<ENT>>", "sep_token": "<<SEP>>", "words_splitter_type": "whitespace", **config}
    return TokenizersEncoder.from_parts(tok, cfg)


def test_the_encoder_builds_the_prompt_the_word_mask_the_spans_and_the_character_maps():
    enc = tiny_encoder()
    e = enc.encode(["Acme pays Ann Lee", "Ann"], ["org", "date"])
    a = e.arrays
    # [CLS] <<ENT>> org <<ENT>> date <<SEP>> Acme pays Ann Lee [SEP]
    assert a["input_ids"][0].tolist() == [1, 4, 6, 4, 7, 5, 8, 9, 10, 11, 2]
    assert a["words_mask"][0].tolist() == [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 0]                       # only text words are numbered, from 1
    assert a["input_ids"][1].tolist() == [1, 4, 6, 4, 7, 5, 10, 2, 0, 0, 0] and a["attention_mask"][1].tolist() == [1] * 8 + [0] * 3
    assert a["text_lengths"].tolist() == [[4], [1]] and e.n_words == [4, 1]
    assert a["span_idx"].shape == (2, 12, 2) and a["span_idx"][0, :4].tolist() == [[0, 0], [0, 1], [0, 2], [1, 1]]
    # 4 words x 3 widths: the spans end at 0 1 2 | 1 2 3 | 2 3 4 | 3 4 5, and a span is valid when it ends inside the text (index <= 3)
    assert a["span_mask"][0].tolist() == [True, True, True, True, True, True, True, True, False, True, False, False]
    assert a["span_mask"][1].tolist() == [True, False, False] + [False] * 9                       # one word: only (0, 0)
    assert e.starts == [[0, 5, 10, 14], [0]] and e.ends == [[4, 9, 13, 17], [3]]


def test_words_follow_gliners_whitespace_splitter_and_labels_keep_their_order_without_repeats():
    enc = tiny_encoder(max_len=10)
    text = "Plan-based (x) U.K."
    e = enc.encode([text], ["org", "date", "org"])
    # `\\w+(?:[-_]\\w+)*|\\S`: a hyphenated word stays whole, every punctuation mark is a word of its own
    assert [text[s:t] for s, t in zip(e.starts[0], e.ends[0])] == ["Plan-based", "(", "x", ")", "U", ".", "K", "."]
    assert e.n_words == [8]
    assert e.arrays["input_ids"][0][:6].tolist() == [1, 4, 6, 4, 7, 5]                             # the repeated label was dropped


def test_text_longer_than_max_len_words_is_cut_like_gliner_does():
    enc = tiny_encoder(max_len=3)
    e = enc.encode(["Acme pays Ann Lee x"], ["org"])
    assert e.n_words == [3] and e.arrays["text_lengths"].tolist() == [[3]]


def test_an_unsupported_splitter_is_an_error():
    with pytest.raises(NerError, match="not supported"):
        tiny_encoder(words_splitter_type="spacy")


def test_auto_falls_back_to_the_gliner_package_but_a_forced_choice_does_not(monkeypatch):
    import ladygraph.ner.litert_gliner as mod
    import ladygraph.ner.tokenizers_encoder as te

    class Boom:
        def __init__(self, *a, **k): raise NerError("no tokenizer.json here")

    class Fallback(FakeEncoder):
        def __init__(self, *a, **k): self.created = True

    monkeypatch.setattr(te, "TokenizersEncoder", Boom)
    monkeypatch.setattr(mod, "_GlinerEncoder", Fallback)
    rt = FakeRuntime({})
    auto = LiteRtGliner("x.tflite", runtime=rt)
    assert getattr(auto._load()[0], "created", False)                                              # fell back
    with pytest.raises(NerError, match="tokenizer.json"):
        LiteRtGliner("x.tflite", runtime=rt, encoder_kind="tokenizers")._load()
    forced = LiteRtGliner("x.tflite", runtime=rt, encoder_kind="gliner")
    assert getattr(forced._load()[0], "created", False)


# ---------- the real model against the PyTorch reference ----------

TFLITE, TOKENIZER = os.environ.get("GLINER_TFLITE", ""), os.environ.get("GLINER_TOKENIZER", "")
TEXTS = ["Apple is looking at buying U.K. startup for $1 billion.", "John lives in New York.", "Elon Musk founded SpaceX in California.",
         "Microsoft paid $2 billion for GitHub.", "Angela Merkel visited Paris last week.", "Sundar Pichai leads Google."]


@pytest.mark.skipif(not TFLITE or not Path(TFLITE).is_file() or not TOKENIZER, reason="needs the GLiNER .tflite and tokenizer: set GLINER_TFLITE and GLINER_TOKENIZER")
def test_the_real_model_matches_the_pytorch_reference_and_handles_empty_and_long_texts():
    pytest.importorskip("ai_edge_litert")
    gliner = pytest.importorskip("gliner")
    labels = ["organization", "location", "person", "money", "name"]
    reference = gliner.GLiNER.from_pretrained(TOKENIZER, load_tokenizer=True, local_files_only=Path(TOKENIZER).exists())
    reference.eval()
    expected = reference.inference(TEXTS, labels, threshold=0.5, flat_ner=True)
    tag = LiteRtGliner(TFLITE, tokenizer=TOKENIZER, device=os.environ.get("GLINER_DEVICE", "cpu"), local_files_only=Path(TOKENIZER).exists())
    got = tag.recognize(TEXTS, labels)
    key = lambda items: [(i["start"], i["end"], i["label"]) if isinstance(i, dict) else (i.start, i.end, i.label) for i in items]
    assert [key(g) for g in got] == [key(e) for e in expected]
    assert any(got) and abs(got[0][0].score - expected[0][0]["score"]) < 0.02                      # same entities, scores within float noise
    mixed = tag.recognize(["", TEXTS[1], "word " * (tag.max_words + 5)], labels)
    assert mixed[0] == [] and key(mixed[1]) == key(expected[1]) and mixed[2] is None                # the empty text did not shift the answer
    assert recognize_all(tag, [TEXTS[0]], labels + ["event", "product"])[0] is not None             # more labels than slots: split and merged


SAMPLES = ["Apple is looking at buying U.K. startup for $1 billion.", "Mức chi hội thảo tối đa 2 triệu đồng/người, do Phòng Hành chính duyệt.",
           "Weight of Hub KHUT: 30%", "Plan-based Q1_2026 results (unaudited) rose 12.5% \u2014 see note #3!", "x",
           "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z", "Tỷ lệ hoàn thành kế hoạch < 90% thì xếp loại tối đa là hoàn thành.",
           "e-mail: ann.lee@example.com; tel +84 24 3825 1234.", "\u0110.\u0110.\u0110. \u2014 \u2018quoted\u2019 and \u201cdouble\u201d text\u2026 with \u2026 ellipsis",
           "\u00bd \u2122 \ufb01ne \u2460 \uff21 ĐĂÂÊÔƠƯ", "tab\there  double  space\nnewline", "日本語のテキスト 한국어 العربية"]


@pytest.mark.skipif(not TOKENIZER or not Path(TOKENIZER).is_dir() or not (Path(TOKENIZER) / "tokenizer.json").is_file(),
                    reason="needs the GLiNER checkpoint folder (tokenizer.json, gliner_config.json): set GLINER_TOKENIZER to it")
def test_the_encoder_gives_the_same_arrays_as_the_gliner_package():
    gliner = pytest.importorskip("gliner")
    from ladygraph.ner.tokenizers_encoder import TokenizersEncoder
    reference = gliner.GLiNER.from_pretrained(TOKENIZER, load_tokenizer=True, local_files_only=True)
    reference.eval()
    collate = reference.create_collator()
    enc = TokenizersEncoder(TOKENIZER)
    for labels in (["organization", "location", "person", "money", "name"], ["performance indicator"], ["đơn vị", "chỉ tiêu"]):
        for i in range(0, len(SAMPLES), 2):
            chunk = SAMPLES[i:i + 2]
            prep = reference.prepare_batch(chunk, labels)
            batch = collate(prep["input_x"], entity_types=labels)
            mine = enc.encode(chunk, labels)
            for key in ("input_ids", "attention_mask", "words_mask", "text_lengths", "span_idx", "span_mask"):
                assert np.array_equal(batch[key].numpy().astype(mine.arrays[key].dtype), mine.arrays[key]), (key, labels, chunk)
            assert prep["start_token_map"] == mine.starts and prep["end_token_map"] == mine.ends


@pytest.mark.skipif(not TFLITE or not Path(TFLITE).is_file() or not TOKENIZER or not Path(TOKENIZER).is_dir(),
                    reason="needs the GLiNER .tflite and the checkpoint folder: set GLINER_TFLITE and GLINER_TOKENIZER")
def test_loading_the_real_tagger_does_not_import_torch_or_the_gliner_package():
    import subprocess
    import sys
    code = ("import sys\nfrom ladygraph.ner.litert_gliner import LiteRtGliner\n"
            f"t = LiteRtGliner({TFLITE!r}, tokenizer={TOKENIZER!r}, device={os.environ.get('GLINER_DEVICE', 'cpu')!r}, local_files_only=True)\n"
            "t.recognize(['Ceiling: 200%'], ['percentage'])\n"
            "print('torch' in sys.modules, 'gliner' in sys.modules, 'transformers' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=str(Path(__file__).parent.parent))
    assert out.stdout.strip().splitlines()[-1] == "False False False", out.stdout + out.stderr[-400:]
