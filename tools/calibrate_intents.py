"""Choose tau and margin of the intent classifier (humanoid_arc_bme/onboard/command/embed_intent.py) on held-out sentences.

A sentence is accepted as intent X when X's best example scores >= tau and leads the second-best intent by >= margin. On
tests/data/intents_heldout.yaml (none of it is in config/intents.yaml) the script takes, among all (tau, margin) with ZERO false accepts,
the pair with the highest recall; ties go to the smaller tau, then the smaller margin. A false accept is a non-command accepted as a
command, or a command accepted as another intent. It writes tau and margin into config/intents.yaml and prints the recall table.
Needs the exported model (tools/export_minilm_onnx.py) and onnxruntime.

    python3 tools/calibrate_intents.py [--dry-run]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from humanoid_arc_bme.onboard.command.embed_intent import INTENTS_PATH, NONE, EmbedIntentClassifier, OnnxEmbedder, decide, load_config, vocabulary_mask
from humanoid_arc_bme.onboard.command.vocabulary import load_vocabulary

HELDOUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "intents_heldout.yaml"


def candidates(values: np.ndarray) -> np.ndarray:
    """Thresholds between the observed values (and just outside them), rounded to the 3 decimals that are written to the config, so the
    pair that is evaluated is exactly the pair that is used."""
    v = np.unique(values)
    return np.unique(np.round(np.concatenate([[v[0] - 1e-3], (v[:-1] + v[1:]) / 2, [v[-1] + 1e-3]]), 3))


def evaluate(scored: list[tuple[str, dict[str, float]]], tau: float, margin: float) -> tuple[int, int]:
    """(correct accepts, false accepts) over (true intent, scores) pairs."""
    right = wrong = 0
    for truth, scores in scored:
        got = decide(scores, tau, margin)
        if got == NONE:
            continue
        right, wrong = (right + 1, wrong) if got == truth else (right, wrong + 1)
    return right, wrong


def calibrate(scored: list[tuple[str, dict[str, float]]]) -> tuple[float, float]:
    best_scores = np.array([max(s.values()) for _, s in scored])
    gaps = np.array([-np.diff(sorted(s.values(), reverse=True)[:2])[0] for _, s in scored])
    best: tuple[int, float, float] | None = None
    for tau in candidates(best_scores):
        for margin in candidates(gaps):
            right, wrong = evaluate(scored, float(tau), float(margin))
            if wrong == 0 and (best is None or right > best[0]):
                best = (right, float(tau), float(margin))
    if best is None:
        raise SystemExit("no (tau, margin) gives zero false accepts")
    return best[1], best[2]


def write_thresholds(path: Path, tau: float, margin: float) -> None:
    text = path.read_text(encoding="utf-8")
    for key, value in (("tau", tau), ("margin", margin)):
        text, n = re.subn(rf"^{key}:.*$", f"{key}: {value:.3f}", text, flags=re.M)
        if n != 1:
            raise SystemExit(f"{path}: expected exactly one `{key}:` line")
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the table, do not write config/intents.yaml")
    args = ap.parse_args()
    cfg = load_config()
    clf = EmbedIntentClassifier(OnnxEmbedder(cfg.model_dir), cfg.examples, cfg.tau, cfg.margin, vocabulary_mask(load_vocabulary()))
    heldout = yaml.safe_load(HELDOUT.read_text(encoding="utf-8"))
    scored = [(intent, clf.scores(s)) for intent, sentences in heldout.items() for s in sentences]
    tau, margin = calibrate(scored)
    print(f"tau {tau:.3f}  margin {margin:.3f}  ({len(scored)} held-out sentences)")
    print(f"{'intent':9} {'n':>3} {'accepted':>9} {'wrong':>6} {'recall':>7}")
    for intent in heldout:
        got = [decide(s, tau, margin) for truth, s in scored if truth == intent]
        ok = sum(g == intent for g in got)
        wrong = sum(g not in (intent, NONE) for g in got)
        print(f"{intent:9} {len(got):3d} {ok:9d} {wrong:6d} {ok / len(got):7.2f}")
    commands = [(t, s) for t, s in scored if t != NONE]
    right, wrong = evaluate(scored, tau, margin)
    print(f"commands: recall {right / len(commands):.3f}; false accepts over all {len(scored)}: {wrong}")
    if not args.dry_run:
        write_thresholds(INTENTS_PATH, tau, margin)
        print(f"written to {INTENTS_PATH}")


if __name__ == "__main__":
    main()
