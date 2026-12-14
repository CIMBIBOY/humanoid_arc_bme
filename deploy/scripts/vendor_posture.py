#!/usr/bin/env python3
"""Operator tool: ONE vendor posture command (sit, squat, stand up from squat / floor) or a read-only look at the vendor locomotion state.

    vendor_posture.py read   --iface eth0                       # reads FSM id / mode / stand height, sends nothing that moves the robot
    vendor_posture.py sit    --iface eth0 [--go --from-fsm N]   # FSM 3  (N = the FSM id `read` showed)
    vendor_posture.py squat  --iface eth0 [--go]                # FSM 2   (C++ SDK id; not in the Python SDK)
    vendor_posture.py stand_from_squat --iface eth0 [--go]      # FSM 706 (Python SDK id)
    vendor_posture.py stand_from_floor --iface eth0 [--go]      # FSM 702 (Python SDK id; robot lying on its back)
    vendor_posture.py stand --iface eth0 [--go]                 # FSM 4   (C++ SDK id StandUp)

Without --go it only prints what it would do. With --go (and --from-fsm = the id `read` showed, which must still be what the robot reports) it asks you to type the command's name, then sends
that one FSM id, waits, and prints the FSM id before and after. A timeout (3104) is reported as "published, outcome unknown", not as not sent. It refuses to send while the SONIC deploy runs on this machine (the vendor service is released then and the id does nothing or
worse). Not imported by the runtime; no model, planner or navigation can call it. Nothing here has been run on the robot: the FSM ids differ between
the C++ and the Python SDK (Start 500 vs 200) and what each does on this firmware is unverified: run `read` first, with the robot standing.
Needs unitree_sdk2py (the robot's Python SDK).
Review 2026-12-10: for a stand-up from the floor use the vendor REMOTE procedure instead: robot FACE UP on a hard flat floor, power on,
wait ~1 min (zero torque), L2+B (damping), L2+X (lie-to-stand); other firmware versions use other combinations (L1+A, L1+UP, ...), so
find the working set with the robot hanging first. The manual says to avoid lying / squatting starts with the Dex3 hands fitted (risk of
damage: the vendor get-up props the robot on its hands). This script has no Damp step, no orientation check, only checks SONIC on this
machine, and the Python client's service name (`loco`) may differ from the C++ one (`sport`).
Have the vendor remote in your hand with its damping combination known; keep people 2 m away.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

FSM = {"sit": 3, "squat": 2, "stand_from_squat": 706, "stand_from_floor": 702, "stand": 4}


def sonic_running() -> bool | None:
    """True = a SONIC deploy process runs on THIS machine; None = could not tell (treated as running). Does not see another machine or container."""
    r = subprocess.run(["pgrep", "-af", "g1_deploy|gear_sonic"], capture_output=True, text=True)
    if r.returncode not in (0, 1):
        return None
    return any("vendor_posture" not in ln and "pgrep" not in ln for ln in r.stdout.splitlines())


def read_state(c):
    """{name: (rpc code, value)}; value None when the reply is not the expected JSON."""
    from unitree_sdk2py.g1.loco import g1_loco_api as api
    got = {}
    for name, rid in (("fsm_id", api.ROBOT_API_ID_LOCO_GET_FSM_ID), ("fsm_mode", api.ROBOT_API_ID_LOCO_GET_FSM_MODE),
                      ("stand_height", api.ROBOT_API_ID_LOCO_GET_STAND_HEIGHT)):
        code, data = c._Call(rid, "{}")
        val = None
        try:
            parsed = json.loads(data) if data else None
            val = parsed.get("data") if isinstance(parsed, dict) else None
        except (ValueError, TypeError):
            pass
        got[name] = (code, val)
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["read", *FSM])
    ap.add_argument("--iface", required=True, help="network interface to the robot, e.g. eth0")
    ap.add_argument("--go", action="store_true", help="really send (otherwise only print)")
    ap.add_argument("--from-fsm", type=int, default=None, help="with --go: the FSM id `read` showed (it must equal the id read just before sending)")
    ap.add_argument("--wait", type=float, default=8.0, help="seconds to wait after sending before reading the state again")
    a = ap.parse_args()
    if a.what != "read":
        print(f"command {a.what}: FSM id {FSM[a.what]}")
        if not a.go:
            print("dry run: nothing sent (add --go --from-fsm <id from `read`>)")
            return 0
        if a.from_fsm is None:
            print("REFUSED: --from-fsm is required with --go: run `read` first and pass the FSM id it showed (706 means squat-to-stand OR stand-to-squat, by state).")
            return 2
        if sonic_running() is not False:
            print("REFUSED: a SONIC deploy appears to run on this machine (or pgrep failed). Stop it first; the vendor service must be the one running.")
            return 2
        print("Note: that check sees only this machine. If SONIC runs on another computer on the robot, stop it there too.")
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
    if a.what == "read":
        return 0 if before["fsm_id"][0] == 0 else 4
    if before["fsm_id"][0] != 0 or before["fsm_id"][1] != a.from_fsm:
        print(f"REFUSED: the vendor service did not report FSM id {a.from_fsm} (got {before['fsm_id']}). Nothing sent.")
        return 4
    if sonic_running() is not False:                                         # SONIC may have been started while you were typing
        print("REFUSED: a SONIC deploy appeared. Nothing sent.")
        return 2
    code = c.SetFsmId(FSM[a.what])
    if code == 0:
        print(f"sent FSM {FSM[a.what]}: accepted (rpc code 0)")
    elif code == 3104:
        print(f"sent FSM {FSM[a.what]}: PUBLISHED, NO REPLY within 10 s (code 3104): the robot may already be moving. Watch it, do NOT send again.")
    else:
        print(f"FSM {FSM[a.what]}: rpc code {code} (not accepted, or the send failed); check the robot before doing anything.")
    time.sleep(a.wait)
    try:
        print("after:", read_state(c))
    except Exception as e:  # noqa: BLE001 - the command has gone out; report, do not traceback
        print("after: could not read the state:", e)
    if code == 0:
        print("After a stand-up: the SONIC start procedure again before any walking (the runtime refuses motion until it stands under SONIC).")
    return 0 if code == 0 else 5


if __name__ == "__main__":
    sys.exit(main())
