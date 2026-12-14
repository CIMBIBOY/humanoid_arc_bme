"""Reflex module for night/trip/loop.py (--reflex PATH): FallGuard with the spec json in env FG_SPEC (default final_spec_v2.json).
   cd ../trip && FG_SPEC=../fall/final_spec_v2.json python loop.py ... --reflex ../fall/fg_reflex.py"""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fall_guard as FG
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fg_hand

def make_reflex(plan):
    spec = json.load(open(os.environ.get("FG_SPEC", str(Path(__file__).with_name("final_spec_v2.json")))))
    g = FG.FallGuard(cfg=spec.get("cfg"), poses=spec.get("poses"), com_b=np.asarray(plan["com_b"][-1]), e_nom=np.asarray(plan["e_ref"][-1]))
    # round 3: with a hand_curl > 0 spec the finger targets reach the sim (class-level patch, see fg_hand.py); otherwise identical to round 2
    return fg_hand.HandGuard(g) if g.cfg.get("hand_curl", 0.0) > 0 else g
