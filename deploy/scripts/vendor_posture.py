#!/usr/bin/env python3
"""Operator tool: ONE vendor posture command (sit, squat, stand up from squat / floor) or a read-only look at the vendor locomotion state.

    vendor_posture.py read   --iface eth0                       # reads FSM id / mode / stand height, sends nothing that moves the robot
    vendor_posture.py sit    --iface eth0 [--go]                # FSM 3
    vendor_posture.py squat  --iface eth0 [--go]                # FSM 2   (C++ SDK id; not in the Python SDK)
    vendor_posture.py stand_from_squat --iface eth0 [--go]      # FSM 706 (Python SDK id)
    vendor_posture.py stand_from_floor --iface eth0 [--go]      # FSM 702 (Python SDK id; robot lying on its back)
    vendor_posture.py stand --iface eth0 [--go]                 # FSM 4   (C++ SDK id StandUp)

Without --go it only prints what it would do. With --go it asks you to type the command's name, then sends that one FSM id, waits, and prints the FSM
id before and after. It refuses to send while the SONIC deploy runs on this machine (the vendor service is released then and the id does nothing or
worse). Not imported by the runtime; no model, planner or navigation can call it. Nothing here has been run on the robot: the FSM ids differ between
the C++ and the Python SDK (Start 500 vs 200) and what each does on this firmware is unverified: run `read` first, with the robot standing, then see
docs/STAND_UP_PLAN.md for the test order. Needs unitree_sdk2py (the robot's Python SDK).
Have the vendor remote in your hand with its damping combination known; keep people 2 m away.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

FSM = {"sit": 3, "squat": 2, "stand_from_squat": 706, "stand_from_floor": 702, "stand": 4}


def sonic_running() -> bool:
    out = subprocess.run(["pgrep", "-af", "g1_deploy|gear_sonic"], capture_output=True, text=True).stdout
    mine = [ln for ln in out.splitlines() if "vendor_posture" not in ln and "pgrep" not in ln]
    return bool(mine)


def read_state(c):
    from unitree_sdk2py.g1.loco import g1_loco_api as api
    got = {}
    for name, rid in (("fsm_id", api.ROBOT_API_ID_LOCO_GET_FSM_ID), ("fsm_mode", api.ROBOT_API_ID_LOCO_GET_FSM_MODE),
                      ("stand_height", api.ROBOT_API_ID_LOCO_GET_STAND_HEIGHT)):
        code, data = c._Call(rid, "{}")
        got[name] = (code, json.loads(data).get("data") if data else None)
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["read", *FSM])
    ap.add_argument("--iface", required=True, help="network interface to the robot, e.g. eth0")
    ap.add_argument("--go", action="store_true", help="really send (otherwise only print)")
    ap.add_argument("--wait", type=float, default=8.0, help="seconds to wait after sending before reading the state again")
    a = ap.parse_args()
    if a.what != "read":
        print(f"command {a.what}: FSM id {FSM[a.what]}")
        if not a.go:
            print("dry run: nothing sent (add --go)")
            return 0
        if sonic_running():
            print("REFUSED: the SONIC deploy appears to be running here (pgrep g1_deploy|gear_sonic). Stop it first; the vendor service must be the one running.")
            return 2
        try:
            typed = input(f"Robot clear, remote in hand, people 2 m away. Type {a.what} to send FSM {FSM[a.what]}: ").strip()
        except EOFError:
            typed = ""
        if typed != a.what:
            print("not confirmed; nothing sent")
            return 3
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    ChannelFactoryInitialize(0, a.iface)
    c = LocoClient()
    c.SetTimeout(10.0)
    c.Init()
    before = read_state(c)
    print("before:", before)
    if a.what != "read":
        code = c.SetFsmId(FSM[a.what])
        print(f"sent FSM {FSM[a.what]}: rpc code {code}")
        time.sleep(a.wait)
        print("after:", read_state(c))
        print("After a stand-up: the SONIC start procedure again before any walking (the runtime refuses motion until it stands under SONIC).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
