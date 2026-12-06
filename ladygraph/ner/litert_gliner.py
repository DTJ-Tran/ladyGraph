"""GLiNER as a LiteRT model on this machine: zero-shot NER (any labels you name, no training) from a `.tflite`, as a `SpanTagger`.

Facts it relies on, from converting and running `gliner_small-v2.5` (the experiment in demoGraphIndex/prep/prepare_gliner):
  * The checkpoint has FIXED shapes baked in: a batch size, a number of subword tokens, a number of words, and a number of label slots.
    A text longer than the words or subwords is not tagged (None); more labels than slots is an error. Read them from `labels_per_call`,
    `max_words`, `max_subwords`, `batch_size`. Give more labels with `ner.recognize_all`.
  * On the GPU the model must run in float32 (`enforce_f32`): the DeBERTa encoder overflows in float16.
  * Tokenization and collation are done by `TokenizersEncoder` (the `tokenizers` library, a regex and numpy): no PyTorch, and no model
    weights loaded for a tokenizer. It matches the `gliner` package exactly (checked on token ids, masks, spans and character maps).
    Using the `gliner` package instead (`encoder_kind="gliner"`, or as the fallback) imports torch (about 14 s) and loads weights (about 8 s).
    What is left in the load is compiling the `.tflite` for the GPU, about 8 s, which is not cached between processes.
  * The decoder (sigmoid scores, greedy choice of non-clashing spans) runs here in numpy and follows GLiNER's own decoder, so its answers
    match `GLiNER.inference` on the same text (the experiment compared them).
  * `gliner_small-v2.5` is an English model. Vietnamese text needs a multilingual checkpoint, or translation first.
  * GLiNER's `prepare_batch` drops empty texts and reports which it kept (`valid_to_orig_idx`). Empty texts are answered here ([]), and the
    map is checked, so a result is never attached to the wrong text.

The runtime (the compiled model) and the encoder (tokenizer and collator) sit behind two small protocols, as the embedder's engine does,
so the logic here is tested without a model file. `ai_edge_litert` and `gliner` are imported only when a real one is built.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from ladygraph.ner.base import DEFAULT_GLINER_CHECKPOINT, NerError, Span
from ladygraph.ner.labels import clashes

log = logging.getLogger("ladygraph.ner.litert_gliner")

DEFAULT_TOKENIZER = DEFAULT_GLINER_CHECKPOINT
INPUT_ORDER = ["input_ids", "attention_mask", "words_mask", "text_lengths", "span_idx", "span_mask"]


class _TooLong(Exception):
    """A text does not fit the model's fixed shapes."""


@dataclass
class Encoded:
    arrays: dict[str, np.ndarray]       # the six model inputs for these texts, as the collator made them (not yet padded)
    n_words: list[int]                  # words per text
    texts: list[str]
    starts: list[list[int]]             # per text: the character offset where each word starts
    ends: list[list[int]]               # ... and where it ends


class _Encoder(Protocol):
    max_width: int                      # the longest span, in words
    pad_id: int
    def encode(self, texts: list[str], labels: list[str]) -> Encoded: ...


class _Runtime(Protocol):
    batch: int                          # fixed shapes of the compiled model
    subwords: int
    words: int
    label_slots: int
    def run(self, fixed: dict[str, np.ndarray]) -> np.ndarray: ...      # logits (batch, words, max_width, label_slots)


# ---------- the decoder (pure numpy, the same rules as GLiNER's SpanDecoder and greedy search) ----------

def decode_spans(logits: np.ndarray, n_words: int, n_labels: int, threshold: float, flat: bool) -> list[tuple[int, int, int, float]]:
    """logits: (words, max_width, label_slots) of one text. Returns [(first word, last word, label index, score)] without clashes."""
    probs = 0.5 * (1.0 + np.tanh(0.5 * logits[:n_words, :, :n_labels]))            # a numerically stable sigmoid
    starts, widths, classes = np.where(probs > threshold)
    cands = [(int(s), int(s + w), int(c), float(probs[s, w, c])) for s, w, c in zip(starts, widths, classes) if s + w < n_words]
    cands.sort(key=lambda x: -x[3])
    kept: list[tuple[int, int, int, float]] = []
    for c in cands:
        if not any(clashes(c[0], c[1] + 1, k[0], k[1] + 1, flat=flat) for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda x: x[0])


def to_spans(words: list[tuple[int, int, int, float]], text: str, starts: list[int], ends: list[int], labels: list[str]) -> list[Span]:
    """Word spans to character spans of `text`."""
    return [Span(starts[s], ends[e], text[starts[s]:ends[e]], labels[c], round(score, 4)) for s, e, c, score in words]


# ---------- the real encoder and runtime, imported lazily ----------

class _GlinerEncoder:
    def __init__(self, tokenizer: str | Path, cache_dir: str | Path | None, local_files_only: bool):
        try:
            from gliner import GLiNER
        except ImportError as exc:
            raise NerError("gliner is not installed here (pip install gliner)") from exc
        self._model = GLiNER.from_pretrained(str(tokenizer), load_tokenizer=True, cache_dir=str(cache_dir) if cache_dir else None,
                                             local_files_only=local_files_only)
        self._model.eval()
        self._collator = self._model.create_collator()
        self.max_width = self._model.config.max_width
        self.pad_id = self._model.data_processor.transformer_tokenizer.pad_token_id

    def encode(self, texts: list[str], labels: list[str]) -> Encoded:
        prep = self._model.prepare_batch(texts, labels)
        if prep["valid_to_orig_idx"] != list(range(len(texts))):
            raise NerError("gliner dropped some texts; the caller must pass non-empty texts only")
        batch = self._collator(prep["input_x"], entity_types=labels)
        return Encoded({k: batch[k].numpy() for k in INPUT_ORDER}, [len(t) for t in prep["tokens"]], prep["valid_texts"],
                       prep["start_token_map"], prep["end_token_map"])


class _LiteRtRuntime:
    def __init__(self, tflite_path: str | Path, device: str, max_width: int):
        try:
            from ai_edge_litert.compiled_model import CompiledModel
            from ai_edge_litert.hardware_accelerator import HardwareAccelerator as HW
            from ai_edge_litert.options import GpuOptions, Options
        except ImportError as exc:
            raise NerError("ai_edge_litert is not installed here (pip install ai-edge-litert)") from exc
        if not Path(tflite_path).is_file():
            raise NerError(f"model file not found: {tflite_path}")
        if device == "gpu":
            self._cm = CompiledModel.from_file(str(tflite_path), options=Options(
                hardware_accelerators=HW.GPU | HW.CPU, gpu_options=GpuOptions(enforce_f32=True)))     # float32: DeBERTa overflows in float16
        elif device == "cpu":
            self._cm = CompiledModel.from_file(str(tflite_path), hardware_accel=HW.CPU)
        else:
            raise ValueError(f"device must be 'gpu' or 'cpu', got {device!r}")
        cm = self._cm
        sig = next(iter(cm.get_signature_list()))
        spec = cm.get_signature_list()[sig]
        self._names, out_name = spec["inputs"], spec["outputs"][0]
        self._details = cm.get_input_tensor_details(sig)
        self._out_shape = tuple(cm.get_output_tensor_details(sig)[out_name]["shape"])
        self._in_bufs, self._out_bufs = cm.create_input_buffers(0), cm.create_output_buffers(0)
        self._keys = [INPUT_ORDER[int(n.split("_")[-1])] for n in self._names]        # the signature names the inputs args_0 .. args_5
        shape = lambda key: tuple(self._details[self._names[self._keys.index(key)]]["shape"])
        self.batch, self.subwords = shape("input_ids")
        self.words = shape("span_idx")[1] // max_width
        self.label_slots = self._out_shape[-1]
        log.info("LiteRT GLiNER on %s: batch=%d subwords=%d words=%d label slots=%d", device, self.batch, self.subwords, self.words, self.label_slots)

    def run(self, fixed: dict[str, np.ndarray]) -> np.ndarray:
        for name, key, buf in zip(self._names, self._keys, self._in_bufs):
            buf.write(fixed[key].astype(self._details[name]["dtype"]))
        self._cm.run_by_index(0, self._in_bufs, self._out_bufs)
        n = int(np.prod(self._out_shape))
        return np.asarray(self._out_bufs[0].read(n, np.float32)).reshape(self._out_shape)


# ---------- the tagger ----------

class LiteRtGliner:
    """`SpanTagger` over a GLiNER `.tflite`. `tokenizer` is a local folder of the checkpoint (it needs `tokenizer.json` and
    `gliner_config.json`) or a Hugging Face name, looked up in `cache_dir` (offline with `local_files_only`). `encoder_kind`: "auto" uses
    `TokenizersEncoder` and falls back to the `gliner` package if that cannot be built; "tokenizers" and "gliner" force one. Loading is lazy:
    the first call (or a property) builds the model."""

    def __init__(self, tflite_path: str | Path, *, tokenizer: str | Path = DEFAULT_TOKENIZER, cache_dir: str | Path | None = None,
                 device: str = "gpu", local_files_only: bool = False, encoder_kind: Literal["auto", "tokenizers", "gliner"] = "auto",
                 runtime: _Runtime | None = None, encoder: _Encoder | None = None):
        self._args = (tflite_path, tokenizer, cache_dir, device, local_files_only)
        self._encoder_kind = encoder_kind
        self._runtime, self._encoder = runtime, encoder
        self._lock = threading.Lock()

    def _load(self) -> tuple[_Encoder, _Runtime]:
        if self._encoder is None:
            _, tokenizer, cache_dir, _, local = self._args
            kind = self._encoder_kind
            if kind != "gliner":
                try:
                    from ladygraph.ner.tokenizers_encoder import TokenizersEncoder
                    self._encoder = TokenizersEncoder(tokenizer, cache_dir=cache_dir, local_files_only=local)
                except NerError as exc:
                    if kind == "tokenizers":
                        raise
                    log.info("TokenizersEncoder is not available (%s); using the gliner package", exc)
            if self._encoder is None:
                self._encoder = _GlinerEncoder(tokenizer, cache_dir, local)
        if self._runtime is None:
            path, _, _, device, _ = self._args
            self._runtime = _LiteRtRuntime(path, device, self._encoder.max_width)
        return self._encoder, self._runtime

    @property
    def labels_per_call(self) -> int:
        return self._load()[1].label_slots

    @property
    def max_words(self) -> int:
        return self._load()[1].words

    @property
    def max_subwords(self) -> int:
        return self._load()[1].subwords

    @property
    def batch_size(self) -> int:
        return self._load()[1].batch

    def recognize(self, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]:
        labels = list(labels)
        with self._lock:
            encoder, runtime = self._load()
            if not labels:
                return [[] for _ in texts]
            if len(labels) > runtime.label_slots:
                raise NerError(f"the model has {runtime.label_slots} label slots, got {len(labels)} labels (use ner.recognize_all)")
            results: list[list[Span] | None] = [[] for _ in texts]
            todo = [i for i, t in enumerate(texts) if t.strip()]                        # an empty text has no spans
            for i in range(0, len(todo), runtime.batch):
                idx = todo[i:i + runtime.batch]
                for j, spans in zip(idx, self._tag_chunk([texts[k] for k in idx], labels, threshold, flat, encoder, runtime)):
                    results[j] = spans
            return results

    async def arecognize(self, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]:
        return await asyncio.to_thread(self.recognize, texts, labels, threshold=threshold, flat=flat)

    def _tag_chunk(self, chunk: list[str], labels: list[str], threshold: float, flat: bool, encoder: _Encoder, runtime: _Runtime) -> list[list[Span] | None]:
        try:
            return self._tag(chunk, labels, threshold, flat, encoder, runtime)
        except _TooLong:
            if len(chunk) == 1:
                log.info("skipped a text that does not fit the model (%d words, %d subwords at most)", runtime.words, runtime.subwords)
                return [None]
            return [r for text in chunk for r in self._tag_chunk([text], labels, threshold, flat, encoder, runtime)]   # only the long text is skipped

    def _tag(self, chunk: list[str], labels: list[str], threshold: float, flat: bool, encoder: _Encoder, runtime: _Runtime) -> list[list[Span]]:
        enc = encoder.encode(chunk, labels)
        a = enc.arrays
        n, length = a["input_ids"].shape
        spans = a["span_idx"].shape[1]
        if length > runtime.subwords or spans > runtime.words * encoder.max_width:
            raise _TooLong
        B, L, S = runtime.batch, runtime.subwords, runtime.words * encoder.max_width

        def pad(arr: np.ndarray, shape: tuple[int, ...], value: Any) -> np.ndarray:
            out = np.full(shape, value, dtype=arr.dtype)
            out[tuple(slice(0, d) for d in arr.shape)] = arr
            return out

        fixed = {"input_ids": pad(a["input_ids"], (B, L), encoder.pad_id), "attention_mask": pad(a["attention_mask"], (B, L), 0),
                 "words_mask": pad(a["words_mask"], (B, L), 0), "text_lengths": pad(a["text_lengths"], (B, 1), 0),
                 "span_idx": pad(a["span_idx"], (B, S, 2), 0), "span_mask": pad(a["span_mask"], (B, S), False)}
        logits = runtime.run(fixed)
        return [to_spans(decode_spans(logits[j], enc.n_words[j], len(labels), threshold, flat), enc.texts[j], enc.starts[j], enc.ends[j], labels)
                for j in range(n)]
