"""The object vocabulary: config/vocabulary.yaml, the one source for the spoken words, the colours, the detector classes and the grasp shapes.

`load_vocabulary()` reads the file and checks every entry; a missing or malformed file is an error, never a silent default (a robot that
does not know its objects must not guess them). Needs PyYAML.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from humanoid_arc_bme.onboard.paths import CONFIG_DIR

VOCABULARY_PATH = CONFIG_DIR / "vocabulary.yaml"
SHAPES = ("cylinder", "box")


def _positive(owner: str, name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{owner}: {name} must be a positive number, got {value!r}")
    return float(value)


def _words(owner: str, name: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(w, str) and w.strip() for w in value):
        raise ValueError(f"{owner}: {name} must be a list of non-empty strings")
    return tuple(value)


@dataclass(frozen=True)
class ObjectSpec:
    """One object: the spoken `aliases`, the `detector_classes` that mean it and the grasp geometry in metres.

    A cylinder has `radius_m` and `height_m`; a box has `size_m` (x, y, z). The fields of the other shape are None.
    """

    label: str
    aliases: tuple[str, ...]
    detector_classes: tuple[str, ...]
    shape: str
    radius_m: float | None = None
    height_m: float | None = None
    size_m: tuple[float, float, float] | None = None

    @classmethod
    def from_entry(cls, label: object, entry: object) -> "ObjectSpec":
        if not isinstance(label, str) or not isinstance(entry, Mapping):
            raise ValueError(f"vocabulary object {label!r}: expected a label and a mapping")
        shape = entry.get("shape")
        if shape not in SHAPES:
            raise ValueError(f"{label}: shape must be one of {SHAPES}, got {shape!r}")
        if shape == "cylinder":
            fields = {"radius_m": _positive(label, "radius_m", entry.get("radius_m")), "height_m": _positive(label, "height_m", entry.get("height_m"))}
        else:
            size = entry.get("size_m")
            if not isinstance(size, (list, tuple)) or len(size) != 3:
                raise ValueError(f"{label}: size_m must be three numbers (x, y, z)")
            fields = {"size_m": tuple(_positive(label, "size_m", v) for v in size)}
        return cls(label, _words(label, "aliases", entry.get("aliases")), _words(label, "detector_classes", entry.get("detector_classes")),
                   shape, **fields)


@dataclass(frozen=True)
class Vocabulary:
    colors: tuple[str, ...]
    objects: Mapping[str, ObjectSpec]

    @property
    def labels(self) -> Mapping[str, tuple[str, ...]]:
        """Canonical label -> spoken words: what the grammar takes."""
        return MappingProxyType({label: spec.aliases for label, spec in self.objects.items()})

    @property
    def label_of_detector_class(self) -> Mapping[str, str]:
        """Detector class name -> canonical label (a class can mean only one object)."""
        out: dict[str, str] = {}
        for label, spec in self.objects.items():
            for cls in spec.detector_classes:
                if out.setdefault(cls, label) != label:
                    raise ValueError(f"detector class {cls!r} belongs to two objects")
        return MappingProxyType(out)


def parse_vocabulary(data: object) -> Vocabulary:
    if not isinstance(data, Mapping) or not isinstance(data.get("objects"), Mapping) or not data["objects"]:
        raise ValueError("vocabulary: expected `colors:` and a non-empty `objects:` mapping")
    vocab = Vocabulary(_words("vocabulary", "colors", data.get("colors")),
                       MappingProxyType({label: ObjectSpec.from_entry(label, entry) for label, entry in data["objects"].items()}))
    vocab.label_of_detector_class  # noqa: B018 - validates that no detector class is claimed twice
    return vocab


@lru_cache(maxsize=None)
def load_vocabulary(path: Path = VOCABULARY_PATH) -> Vocabulary:
    import yaml

    return parse_vocabulary(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
