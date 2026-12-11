"""The page's JSON must parse in a browser: no Infinity / NaN (the obstacle stage reports "nothing in range" as an infinity)."""

import json
import math

from humanoid_arc_bme.onboard.runtime.web.server import WebApp, _finite


def _strict(b: bytes):
    return json.loads(b, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_infinity_and_nan_become_null():
    code, ctype, body = WebApp._json(object.__new__(WebApp), {"obstacle": {"distance": math.inf, "cap": -math.inf, "x": math.nan, "l": [1, math.inf]}, "ok": 1.5})
    assert code == 200 and ctype == "application/json"
    assert _strict(body) == {"obstacle": {"distance": None, "cap": None, "x": None, "l": [1, None]}, "ok": 1.5}


def test_finite_data_is_unchanged():
    d = {"a": [1, 2.5, None, "s"], "b": {"c": True}}
    assert _finite(d) == d
    assert _strict(WebApp._json(object.__new__(WebApp), d)[2]) == d
