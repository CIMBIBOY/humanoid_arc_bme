"""config/vocabulary.yaml: the one list of objects. Loading, validation, and the grammar taking its words from it."""

import pytest
import yaml

from humanoid_arc_bme.onboard.command import DEFAULT_COLORS, DEFAULT_LABELS, Fetch, LocalGrammarParser, Reject, load_vocabulary
from humanoid_arc_bme.onboard.command.vocabulary import VOCABULARY_PATH, parse_vocabulary

STAPLER = {"aliases": ["stapler"], "detector_classes": [], "shape": "box", "size_m": [0.05, 0.12, 0.06]}


def _data():
    return yaml.safe_load(VOCABULARY_PATH.read_text(encoding="utf-8"))


def test_the_seed_objects_and_their_grasp_shapes():
    vocab = load_vocabulary()
    assert set(vocab.objects) == {"cup", "bottle", "can", "box", "bowl"}
    cup, bottle, can, box = (vocab.objects[k] for k in ("cup", "bottle", "can", "box"))
    assert cup.aliases == ("cup", "mug") and (cup.shape, cup.radius_m, cup.height_m) == ("cylinder", 0.04, 0.10)
    assert (bottle.radius_m, bottle.height_m) == (0.033, 0.20) and (can.radius_m, can.height_m) == (0.033, 0.12)
    assert box.aliases == ("box", "cube", "block") and (box.shape, box.size_m, box.radius_m) == ("box", (0.05, 0.05, 0.10), None)
    assert "red" in vocab.colors and "gray" in vocab.colors


def test_detector_classes_map_back_to_the_label():
    assert load_vocabulary().label_of_detector_class == {"cup": "cup", "bottle": "bottle", "bowl": "bowl"}


def test_the_grammar_defaults_are_the_vocabulary():
    vocab = load_vocabulary()
    assert DEFAULT_LABELS == vocab.labels and DEFAULT_COLORS == vocab.colors
    assert LocalGrammarParser().parse("bring me the red mug") == Fetch("cup", "red")


def test_adding_an_object_is_adding_one_entry():
    data = _data()
    assert isinstance(LocalGrammarParser().parse("bring me the stapler"), Reject)
    data["objects"]["stapler"] = STAPLER
    vocab = parse_vocabulary(data)
    parser = LocalGrammarParser(labels=vocab.labels, colors=vocab.colors)
    assert parser.parse("bring me the red stapler") == Fetch("stapler", "red")
    assert vocab.objects["stapler"].size_m == (0.05, 0.12, 0.06)


@pytest.mark.parametrize("change,match", [
    (lambda o: o["cup"].update(shape="sphere"), "shape"),
    (lambda o: o["cup"].update(radius_m=-0.04), "radius_m"),
    (lambda o: o["cup"].update(height_m="tall"), "height_m"),
    (lambda o: o["box"].update(size_m=[0.05, 0.05]), "size_m"),
    (lambda o: o["cup"].pop("aliases"), "aliases"),
    (lambda o: o["cup"].pop("detector_classes"), "detector_classes"),
    (lambda o: o["can"].update(detector_classes=["cup"]), "two objects"),
])
def test_a_malformed_entry_fails_loudly(change, match):
    data = _data()
    change(data["objects"])
    with pytest.raises(ValueError, match=match):
        parse_vocabulary(data)


@pytest.mark.parametrize("data", [None, {}, {"colors": ["red"], "objects": {}}, {"objects": {"cup": {}}}, {"colors": "red", "objects": {"cup": {}}}])
def test_a_malformed_file_fails_loudly(data):
    with pytest.raises(ValueError):
        parse_vocabulary(data)


def test_a_missing_file_is_an_error_not_a_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_vocabulary(tmp_path / "absent.yaml")
