"""Embedding intent classifier: tokenizer, acceptance rule, vocabulary masking, fallbacks. The logic runs on a fake deterministic embedder
(no model needed); the tests with the real model skip when ~/g1_models/minilm or onnxruntime is absent."""

import logging
from pathlib import Path

import numpy as np
import pytest
import yaml

from humanoid_arc_bme.onboard.command import CompositeParser, Fetch, INTENTS, Move, Reject, Stop, load_vocabulary
from humanoid_arc_bme.onboard.command.embed_intent import (INTENTS_PATH, NONE, EmbedIntentClassifier, OnnxEmbedder, WordPieceTokenizer,
                                                           decide, load_classifier, load_config, vocabulary_mask)

HELDOUT = Path(__file__).resolve().parents[1] / "data" / "intents_heldout.yaml"
MODEL_DIR = load_config().model_dir
HAVE_MODEL = (MODEL_DIR / "model.onnx").exists() and (MODEL_DIR / "vocab.txt").exists()
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason=f"no exported model in {MODEL_DIR}")

# ------------------------------------------------------------------------------------------------ tokenizer


@pytest.fixture
def tiny_vocab(tmp_path):
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "bring", "me", "the", "un", "##aff", "##able", "cafe", "!", ",", "mug", "a"]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(words) + "\n", encoding="utf-8")
    return WordPieceTokenizer(path, max_tokens=8)


def test_tokenizer_lowercases_splits_punctuation_and_adds_cls_sep(tiny_vocab):
    t = tiny_vocab.vocab
    assert tiny_vocab.encode("Bring ME the mug!") == [t["[CLS]"], t["bring"], t["me"], t["the"], t["mug"], t["!"], t["[SEP]"]]
    assert tiny_vocab.encode("bring,me") == [t["[CLS]"], t["bring"], t[","], t["me"], t["[SEP]"]]


def test_tokenizer_wordpiece_accents_unknown_and_empty(tiny_vocab):
    t = tiny_vocab.vocab
    assert tiny_vocab.encode("unaffable") == [t["[CLS]"], t["un"], t["##aff"], t["##able"], t["[SEP]"]]
    assert tiny_vocab.encode("Café") == [t["[CLS]"], t["cafe"], t["[SEP]"]]
    assert tiny_vocab.encode("unaffablex") == [t["[CLS]"], t["[UNK]"], t["[SEP]"]]
    assert tiny_vocab.encode("   ") == [t["[CLS]"], t["[SEP]"]]


def test_tokenizer_truncates_to_the_maximum_keeping_the_sep(tiny_vocab):
    ids = tiny_vocab.encode("a " * 50)
    t = tiny_vocab.vocab
    assert len(ids) == 8 and ids[0] == t["[CLS]"] and ids[-1] == t["[SEP]"]


@pytest.mark.skipif(not (MODEL_DIR / "vocab.txt").exists(), reason="no MiniLM vocab.txt")
def test_tokenizer_matches_known_minilm_ids():
    tok = WordPieceTokenizer(MODEL_DIR / "vocab.txt")
    assert tok.encode("bring me the red mug") == [101, 3288, 2033, 1996, 2417, 14757, 102]
    assert tok.encode("Turn LEFT 90 degrees!") == [101, 2735, 2187, 3938, 5445, 999, 102]
    assert tok.encode("unaffable") == [101, 14477, 20961, 3468, 102]
    assert len(tok.encode("a " * 100)) == 64


# ------------------------------------------------------------------------------------------------ acceptance rule


def test_decide_needs_tau_and_margin():
    scores = {"fetch": 0.80, "pick": 0.60, "none": 0.1}
    assert decide(scores, tau=0.7, margin=0.15) == "fetch"
    assert decide(scores, tau=0.85, margin=0.15) == NONE       # best below tau
    assert decide(scores, tau=0.7, margin=0.25) == NONE        # lead below the margin
    assert decide({"fetch": 0.9}, tau=0.7, margin=0.5) == "fetch"
    assert decide({"none": 0.9, "pick": 0.1}, tau=0.7, margin=0.15) == NONE


VOCAB = ("bring me fetch get a drink move forward back meters stop now hello weather nice".split())


def fake_embed(text: str) -> np.ndarray:
    """Bag of known words, unit length: fully deterministic, similar sentences share words."""
    v = np.zeros(len(VOCAB) + 1)
    for word in text.lower().split():
        v[VOCAB.index(word) if word in VOCAB else len(VOCAB)] += 1.0
    return v / np.linalg.norm(v)


EXAMPLES = {"fetch": ["bring me a drink", "fetch me a drink"], "move": ["move forward meters", "move back meters"],
            "stop": ["stop now"], "none": ["hello weather", "nice weather"]}


def make(tau=0.7, margin=0.15, **kw):
    return EmbedIntentClassifier(fake_embed, EXAMPLES, tau, margin, **kw)


def test_the_nearest_example_decides_and_the_answer_is_certain():
    assert make().classify("bring me a drink", (*INTENTS, "none"), {}) == ("fetch", 1.0)
    assert make().classify("move forward meters", (*INTENTS, "none"), {}) == ("move", 1.0)


def test_a_far_or_ambiguous_sentence_is_none():
    assert make().classify("hello", (*INTENTS, "none"), {}) == ("none", 0.0)               # a non-command
    assert make().classify("zzz yyy", (*INTENTS, "none"), {}) == ("none", 0.0)             # unknown words: far from everything
    both = "bring me stop now"                                                             # stop 0.71, fetch 0.50: a lead of 0.21
    assert make(tau=0.3, margin=0.2).classify(both, (*INTENTS, "none"), {}) == ("stop", 1.0)
    assert make(tau=0.3, margin=0.25).classify(both, (*INTENTS, "none"), {}) == ("none", 0.0)


def test_an_intent_outside_the_options_is_none():
    assert make().classify("bring me a drink", ("move", "none"), {}) == ("none", 0.0)


def test_scores_are_the_best_cosine_per_intent():
    s = make().scores("stop now")
    assert s["stop"] == pytest.approx(1.0) and set(s) == set(EXAMPLES) and s["move"] < 0.2


def test_the_vocabulary_mask_hides_object_words_and_colours_but_not_the_modal_verb():
    mask = vocabulary_mask(load_vocabulary())
    assert mask("Bring me the red mug") == "bring me the object"
    assert mask("pick up two bottles and a grey can") == "pick up two object and a object"
    assert mask("can you see a cup") == "can you see a object"
    assert mask("go forward 2 meters") == "go forward 2 meters"


def test_the_mask_applies_to_examples_and_queries_alike():
    clf = make(mask=lambda t: t.replace("coffee", "drink"))
    assert clf.classify("bring me a coffee", (*INTENTS, "none"), {}) == ("fetch", 1.0)


# ------------------------------------------------------------------------------------------------ with the composite parser


def composite(embed=fake_embed, **kw):
    return CompositeParser(classifier=EmbedIntentClassifier(embed, EXAMPLES, 0.5, 0.1), **kw)


def test_the_classifier_gives_the_intent_and_the_grammar_gives_object_and_colour():
    p = composite()
    # unknown words ("hello", "kindly") make the grammar reject; the classifier says fetch; the grammar extracts the object
    assert p.parse("bring me a drink kindly red mug") == Fetch("cup", "red") and p.last_source == "classifier"


def test_the_classifier_never_invents_an_object_or_a_number():
    p = composite()
    out = p.parse("bring me a drink")
    assert isinstance(out, Reject) and "understood as 'fetch'" in out.reason
    out = p.parse("move forward meters")
    assert isinstance(out, Reject) and "understood as 'move'" in out.reason


def test_a_non_command_stays_the_grammar_rejection():
    p = composite()
    assert isinstance(p.parse("hello nice weather"), Reject) and p.last_source == "local"


def test_stop_is_the_grammars_before_the_classifier_is_asked():
    calls = []
    p = composite(lambda text: calls.append(text) or fake_embed(text))
    n = len(calls)
    assert isinstance(p.parse("please stop right now"), Stop) and len(calls) == n


@pytest.mark.parametrize("exc", [TimeoutError("slow"), RuntimeError("onnx failed"), ValueError("bad")])
def test_a_failing_embedder_falls_back_to_the_grammar_rejection(exc):
    state = {"fail": False}

    def embed(text):
        if state["fail"]:
            raise exc
        return fake_embed(text)

    p = composite(embed)
    state["fail"] = True
    assert isinstance(p.parse("bring me a drink kindly red mug"), Reject) and "classifier" in p.last_error
    assert p.parse("go forward 2 meters") == Move(2.0, 0.0)           # the grammar never needs the classifier


# ------------------------------------------------------------------------------------------------ loading and the config files


def test_a_missing_model_means_grammar_only_and_is_logged_once(tmp_path, caplog):
    cfg = yaml.safe_load(INTENTS_PATH.read_text(encoding="utf-8"))
    cfg["model_dir"] = str(tmp_path / "nowhere")
    path = tmp_path / "intents.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert load_classifier(path) is None
    assert len(caplog.records) == 1 and "grammar only" in caplog.text


def test_the_config_and_the_heldout_set_are_consistent():
    cfg = load_config()
    assert set(cfg.examples) == {*INTENTS, "none"} - {"door"} and all(len(v) >= 8 for v in cfg.examples.values())
    heldout = yaml.safe_load(HELDOUT.read_text(encoding="utf-8"))
    assert set(heldout) == set(cfg.examples)
    assert sum(map(len, heldout.values())) >= 120 and len(heldout["none"]) >= 30
    train = {s.lower() for v in cfg.examples.values() for s in v}
    assert not [s for v in heldout.values() for s in v if s.lower() in train]
    assert 0.0 < cfg.tau < 1.0 and 0.0 <= cfg.margin < 1.0


@needs_model
def test_the_real_model_gives_zero_false_accepts_on_the_heldout_set():
    pytest.importorskip("onnxruntime")
    clf = load_classifier()
    assert clf is not None
    heldout = yaml.safe_load(HELDOUT.read_text(encoding="utf-8"))
    options = (*INTENTS, "none")
    accepted = wrong = commands = 0
    for truth, sentences in heldout.items():
        for s in sentences:
            got = clf.classify(s, options, {})[0]
            commands += truth != NONE
            accepted += got == truth != NONE
            wrong += got not in (truth, NONE)
    assert wrong == 0 and accepted / commands >= 0.75


@needs_model
def test_the_real_embedding_is_a_unit_vector_and_a_paraphrase_is_nearer_than_a_stranger():
    pytest.importorskip("onnxruntime")
    embed = OnnxEmbedder(MODEL_DIR)
    a, b, c = embed("bring me the red mug"), embed("fetch my cup for me"), embed("the weather is nice")
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5) and a @ b > a @ c
