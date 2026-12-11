"""Check or select the vendor motion mode (run inside the g1_slam image, see deploy/sonic). `check` is read-only.
Usage: vendor_mode.py check | select <name>      ('' = released = developer mode, 'ai' = the vendor's built-in control)"""
import sys
import time

sys.path.insert(0, "/home/unitree/unitree_sdk2_python")
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient  # noqa: E402
from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: E402

ChannelFactoryInitialize(0, "enP8p1s0")
c = MotionSwitcherClient()
c.SetTimeout(5.0)
c.Init()
_status, result = c.CheckMode()
name = (result or {}).get("name", "")
print(f"mode: {name!r}" + ("  (developer mode: vendor control released)" if not name else ""))
if sys.argv[1:2] == ["select"]:
    want = sys.argv[2]
    print("select:", c.SelectMode(want))
    time.sleep(3)
    _status, result = c.CheckMode()
    name = (result or {}).get("name", "")
    print(f"mode after: {name!r}")
    sys.exit(0 if name == want else 1)
