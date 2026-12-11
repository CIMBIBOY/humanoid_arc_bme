"""Natural-language command layer: operator sentences become typed, validated commands through a deterministic grammar.

No model is needed; the object words come from config/vocabulary.yaml. `LocalGrammarParser.parse` returns a Command for every
input; anything it does not understand is a `Reject` with a reason. `resolve_pick` checks a pick against the objects currently
visible. `CompositeParser` can add an optional intent classifier (the local sentence embedding in embed_intent.py, Jev or any
other) for sentences the grammar does not understand; numbers, objects and colours always come from the grammar.
"""

from .composite import CompositeParser, IntentClassifier
from .grammar import DEFAULT_COLORS, DEFAULT_LABELS, MAX_CHARS, LocalGrammarParser
from .resolve import VisibleObject, resolve_pick, summarize
from .types import (DOOR_MODES, INTENTS, PLACE_SIDES, Command, CommandLimits, Fetch, Move, OpenDoor, Pick, Place, Reject, Release, Route, Status,
                    Stop, Turn, intent_of)
from .vocabulary import ObjectSpec, Vocabulary, load_vocabulary

__all__ = [
    "Command", "CommandLimits", "CompositeParser", "IntentClassifier", "DEFAULT_COLORS", "DEFAULT_LABELS", "INTENTS", "LocalGrammarParser", "MAX_CHARS",
    "DOOR_MODES", "Fetch", "Move", "ObjectSpec", "OpenDoor", "PLACE_SIDES", "Route", "Pick", "Place", "Reject", "Release", "Status", "Stop", "Turn",
    "Vocabulary", "VisibleObject", "intent_of", "load_vocabulary", "resolve_pick", "summarize",
]
