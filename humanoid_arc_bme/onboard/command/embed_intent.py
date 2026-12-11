"""Local intent classifier for `CompositeParser`: a sentence embedding (all-MiniLM-L6-v2, ONNX, CPU) and the nearest labelled example.

The intent of a sentence is the intent of the most similar example sentence in config/intents.yaml (cosine of unit vectors). The answer
is accepted only when the best intent scores >= `tau` AND leads the second-best intent by >= `margin`; otherwise the answer is "none"
and the grammar's own rejection stands. `tau` and `margin` are set by tools/calibrate_intents.py so that held-out non-commands give zero
false accepts. The classifier answers only with an intent name: labels, numbers and colours come from the grammar (CompositeParser). So that the intent
does not depend on which object is named (and a new object in config/vocabulary.yaml needs no new example), the object words of the
vocabulary are replaced by "object" and the colour words are dropped, in the examples and in the operator's sentence alike.

Without a usable model (missing or corrupt files, or no onnxruntime) `load_classifier` returns None and the robot runs on the grammar alone (logged once).
numpy and the standard library at import time; onnxruntime is imported when the model is loaded.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from humanoid_arc_bme.onboard.command.vocabulary import Vocabulary, load_vocabulary
from humanoid_arc_bme.onboard.paths import CONFIG_DIR

log = logging.getLogger(__name__)

INTENTS_PATH = CONFIG_DIR / "intents.yaml"
MAX_TOKENS = 64
MAX_WORD_CHARS = 100
NONE = "none"


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    return 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126 or unicodedata.category(ch).startswith("P")


class WordPieceTokenizer:
    """BERT uncased tokenizer over the model's vocab.txt: lower case, accents removed, split at spaces and punctuation, greedy
    longest-match WordPiece ("##" continuations, [UNK] for a word with no match), [CLS] ... [SEP], at most `max_tokens` ids.
    Characters of CJK scripts are not split into single characters (the operator's sentences are English)."""

    def __init__(self, vocab_path: str | Path, max_tokens: int = MAX_TOKENS) -> None:
        lines = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.vocab = {token: i for i, token in enumerate(lines)}
        self.max_tokens = max_tokens
        self._cls, self._sep, self._unk = (self.vocab[t] for t in ("[CLS]", "[SEP]", "[UNK]"))

    @staticmethod
    def _basic(text: str) -> list[str]:
        text = unicodedata.normalize("NFD", text.lower())
        text = "".join(c if not c.isspace() else " " for c in text if unicodedata.category(c) not in ("Mn", "Cc", "Cf") or c.isspace())
        words: list[str] = []
        for word in text.split():
            current = ""
            for ch in word:
                if _is_punctuation(ch):
                    words += [current, ch] if current else [ch]
                    current = ""
                else:
                    current += ch
            if current:
                words.append(current)
        return words

    def _wordpiece(self, word: str) -> list[int]:
        if len(word) > MAX_WORD_CHARS:
            return [self._unk]
        ids: list[int] = []
        start = 0
        while start < len(word):
            end, found = len(word), None
            while start < end:
                piece = ("##" if start else "") + word[start:end]
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self._unk]
            ids.append(found)
            start = end
        return ids

    def encode(self, text: str) -> list[int]:
        ids = [i for word in self._basic(text) for i in self._wordpiece(word)]
        return [self._cls, *ids[:self.max_tokens - 2], self._sep]


class OnnxEmbedder:
    """Sentence -> unit vector: the model's token vectors, mean-pooled over the attention mask, L2-normalised (as sentence-transformers)."""

    def __init__(self, model_dir: str | Path) -> None:
        import onnxruntime as ort

        model_dir = Path(model_dir).expanduser()
        self.tokenizer = WordPieceTokenizer(model_dir / "vocab.txt")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self._inputs = [i.name for i in self._session.get_inputs()]

    def __call__(self, text: str) -> np.ndarray:
        ids = np.asarray([self.tokenizer.encode(text)], dtype=np.int64)
        mask = np.ones_like(ids)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        tokens = self._session.run(None, {name: feed[name] for name in self._inputs})[0][0]
        pooled = (tokens * mask[0][:, None]).sum(axis=0) / mask.sum()
        return pooled / max(float(np.linalg.norm(pooled)), 1e-12)


def decide(scores: Mapping[str, float], tau: float, margin: float) -> str:
    """The accepted intent for per-intent scores, or "none": the best must reach `tau` and lead the second best by `margin`."""
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_intent, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    return best_intent if best >= tau and best - second >= margin else NONE


def vocabulary_mask(vocab: Vocabulary) -> Callable[[str], str]:
    """Function that replaces the object words (and their plurals) of `vocab` by "object" and removes its colour words."""
    objects = sorted({w for words in vocab.labels.values() for w in (*words, *vocab.labels)}, key=len, reverse=True)
    object_re = re.compile(rf"\b(?:{'|'.join(map(re.escape, objects))})s?\b(?!\s+you\b)")   # "can you ..." is the modal verb, not the object
    colour_re = re.compile(rf"\b(?:{'|'.join(map(re.escape, (*vocab.colors, 'grey')))})\s+")
    return lambda text: object_re.sub("object", colour_re.sub("", text.lower()))


class EmbedIntentClassifier:
    """`IntentClassifier` over any `embed(text) -> unit vector` and labelled example sentences (intent -> sentences).
    `mask` rewrites every sentence (examples and queries) before it is embedded: see `vocabulary_mask`.

    The acceptance rule (tau, margin) is applied here, so `classify` answers probability 1.0 for an accepted intent and 0.0 for "none":
    CompositeParser's `min_prob` then does not add a second, different threshold.
    """

    def __init__(self, embed: Callable[[str], np.ndarray], examples: Mapping[str, Sequence[str]], tau: float, margin: float,
                 mask: Callable[[str], str] = str) -> None:
        self.embed, self.tau, self.margin, self._mask = embed, float(tau), float(margin), mask
        self._vectors = {intent: np.stack([embed(mask(s)) for s in sentences]) for intent, sentences in examples.items()}

    def scores(self, text: str) -> dict[str, float]:
        """Per intent: the highest cosine between `text` and that intent's examples."""
        v = self.embed(self._mask(text))
        return {intent: float((vectors @ v).max()) for intent, vectors in self._vectors.items()}

    def classify(self, text: str, options: Sequence[str], context: Mapping) -> tuple[str, float]:
        intent = decide(self.scores(text), self.tau, self.margin)
        return (intent, 1.0) if intent in options and intent != NONE else (NONE, 0.0)


@dataclass(frozen=True)
class IntentConfig:
    model_dir: Path
    tau: float
    margin: float
    examples: Mapping[str, tuple[str, ...]]


def load_config(path: Path = INTENTS_PATH) -> IntentConfig:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return IntentConfig(Path(data["model_dir"]).expanduser(), float(data["tau"]), float(data["margin"]),
                        {intent: tuple(sentences) for intent, sentences in data["examples"].items()})


def load_classifier(path: Path = INTENTS_PATH) -> EmbedIntentClassifier | None:
    """The classifier of config/intents.yaml, or None (logged once) when the model or onnxruntime is missing: the grammar then works alone."""
    cfg = load_config(path)
    try:
        embedder = OnnxEmbedder(cfg.model_dir)
    except Exception as exc:  # noqa: BLE001 - missing or corrupt files, no onnxruntime: the grammar alone is the safe fallback
        log.warning("intent classifier unavailable, grammar only: %s: %s", type(exc).__name__, exc)
        return None
    return EmbedIntentClassifier(embedder, cfg.examples, cfg.tau, cfg.margin, vocabulary_mask(load_vocabulary()))
