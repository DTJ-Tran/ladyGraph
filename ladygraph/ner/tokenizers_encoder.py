"""GLiNER's input preparation without PyTorch: the `tokenizers` library, a regex and numpy.

Using the `gliner` package for tokenization imports torch (about 14 s, hundreds of MB) and loads model weights that the `.tflite` makes
unnecessary (about 8 s). What it does for a span model is short, and this reproduces it:

    words    the regex `\\w+(?:[-_]\\w+)*|\\S`, with each word's character offsets (GLiNER's "whitespace" splitter)
    prompt   `<<ENT>> label <<ENT>> label ... <<SEP>>`, then the words; the whole thing is tokenized as pre-split words
    mask     `words_mask`: the first subword of each TEXT word holds the word's number (1, 2, ...); the prompt, special tokens and
             continuation subwords hold 0
    spans    every (start, start + width) for width 0 .. max_width - 1, and a mask that is True where the span ends inside the text

It was checked against GLiNER's own collator: identical arrays (token ids, masks, spans, character maps) on a varied set of texts and label
lists, including Vietnamese, punctuation, numbers and symbols outside the vocabulary (tests/test_ner.py, run when the checkpoint is available).
The checkpoint's `tokenizer.json` normalizes with NFKC where GLiNER's tokenizer uses NFC; the encoder sets GLiNER's normalizer. Only the whitespace splitter and the span model are supported; anything else raises, and `LiteRtGliner` falls
back to the `gliner` package.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from ladygraph.ner.base import NerError

_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
FILES = ["tokenizer.json", "gliner_config.json"]


class TokenizersEncoder:
    """Implements the encoder protocol of `litert_gliner`. `checkpoint` is a folder holding `tokenizer.json` and `gliner_config.json`, or
    a Hugging Face name (those two files are fetched, or found in `cache_dir`, with `huggingface_hub`)."""

    def __init__(self, checkpoint: str | Path, *, cache_dir: str | Path | None = None, local_files_only: bool = False):
        folder = self._folder(checkpoint, cache_dir, local_files_only)
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise NerError("tokenizers is not installed here (pip install tokenizers)") from exc
        from tokenizers import Regex, normalizers
        config = json.loads((folder / "gliner_config.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # The checkpoint's tokenizer.json normalizes with an NFKC character map ("…" becomes "..."), but GLiNER's own tokenizer, the one the model
        # was run and validated with, normalizes with NFC only ("…" is out of vocabulary). Same vocabulary, so only the normalizer differs.
        tokenizer.normalizer = normalizers.Sequence([normalizers.Replace(Regex(r"\s{2,}|[\n\r\t]"), " "), normalizers.NFC(),
                                                      normalizers.Strip(left=False, right=True)])
        self._setup(tokenizer, config)

    @classmethod
    def from_parts(cls, tokenizer: Any, config: dict) -> "TokenizersEncoder":
        """For tests: a ready tokenizer object and the config dict."""
        self = cls.__new__(cls)
        self._setup(tokenizer, config)
        return self

    def _setup(self, tokenizer: Any, config: dict) -> None:
        if config.get("words_splitter_type", "whitespace") != "whitespace":
            raise NerError(f"words_splitter_type {config['words_splitter_type']!r} is not supported here (only whitespace)")
        self._tok = tokenizer
        self._tok.no_padding()
        self.max_width = int(config["max_width"])
        self.max_len = int(config.get("max_len", 384))
        self._ent, self._sep = config["ent_token"], config["sep_token"]
        pad = tokenizer.token_to_id("[PAD]")
        self.pad_id = 0 if pad is None else pad

    @staticmethod
    def _folder(checkpoint: str | Path, cache_dir: str | Path | None, local_files_only: bool) -> Path:
        path = Path(str(checkpoint))
        if path.is_dir():
            missing = [f for f in FILES if not (path / f).is_file()]
            if missing:
                raise NerError(f"{path} lacks {', '.join(missing)}")
            return path
        try:
            from huggingface_hub import snapshot_download
            return Path(snapshot_download(str(checkpoint), allow_patterns=FILES, cache_dir=str(cache_dir) if cache_dir else None,
                                          local_files_only=local_files_only))
        except Exception as exc:
            raise NerError(f"cannot find the checkpoint {checkpoint!r}: {exc}") from exc

    def encode(self, texts: list[str], labels: list[str]):
        from ladygraph.ner.litert_gliner import Encoded
        prompt = [w for label in dict.fromkeys(labels) for w in (self._ent, str(label))] + [self._sep]
        rows, all_words = [], []
        for text in texts:
            words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)][:self.max_len]
            enc = self._tok.encode(prompt + [w for w, _, _ in words], is_pretokenized=True)
            mask, previous = [], None
            for word_id in enc.word_ids:
                first = word_id is not None and word_id != previous and word_id >= len(prompt)
                mask.append(word_id - len(prompt) + 1 if first else 0)
                previous = word_id
            rows.append((enc.ids, enc.attention_mask, mask, len(words)))
            all_words.append(words)
        n, length = len(rows), max(len(r[0]) for r in rows)
        spans = max(max(r[3], 1) * self.max_width for r in rows)
        arrays = {"input_ids": np.full((n, length), self.pad_id, dtype=np.int64), "attention_mask": np.zeros((n, length), dtype=np.int64),
                  "words_mask": np.zeros((n, length), dtype=np.int64), "text_lengths": np.zeros((n, 1), dtype=np.int64),
                  "span_idx": np.zeros((n, spans, 2), dtype=np.int64), "span_mask": np.zeros((n, spans), dtype=bool)}
        for i, (ids, attention, mask, n_words) in enumerate(rows):
            arrays["input_ids"][i, :len(ids)], arrays["attention_mask"][i, :len(ids)], arrays["words_mask"][i, :len(ids)] = ids, attention, mask
            arrays["text_lengths"][i, 0] = n_words
            starts = np.repeat(np.arange(n_words), self.max_width)
            idx = np.stack([starts, starts + np.tile(np.arange(self.max_width), n_words)], axis=1) if n_words else np.zeros((0, 2), dtype=np.int64)
            arrays["span_idx"][i, :len(idx)] = idx
            arrays["span_mask"][i, :len(idx)] = idx[:, 1] <= n_words - 1 if n_words else False
        return Encoded(arrays, [r[3] for r in rows], list(texts), [[s for _, s, _ in w] for w in all_words], [[e for _, _, e in w] for w in all_words])
