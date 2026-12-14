"""wait_for_deploy() against a FAKE deploy process (a python script whose command line contains g1_deploy_onnx_ref):
patch v3 log lines, <gate>.status, /proc/<pid>/environ, exit 2 before the gate."""
import os
import subprocess
import sys
import time

import pytest

import getup_runner as g
from getup_helpers import ZeroPolicy, concat, lying

FAKE = r'''
import os, sys, time
log, mode = sys.argv[1], sys.argv[2]
gate = os.environ.get("SONIC_START_GATE_FILE", "")
ramp = os.environ.get("SONIC_STANDING_START_RAMP_S")
def out(s):
    with open(log, "a") as f: f.write(s + "\n")
def status(s):
    with open(gate + ".status", "a") as f: f.write(s + "\n")
out(f"[standing-start] config: SONIC_START_GATE_FILE={gate} SONIC_STANDING_START_RAMP_S={ramp} SONIC_START_GATE_TIMEOUT_S=(unset)")
if mode == "bad_ramp":
    out("[standing-start] ERROR: invalid SONIC_STANDING_START_RAMP_S='9' (need 0.5 .. 3) -> exiting (2), NO command was sent")
    status("config-error: invalid SONIC_STANDING_START_RAMP_S='9' (need 0.5 .. 3)")
    sys.exit(2)
out("[standing-start] mode: standing start, INIT ramp 0.500000 s, gated")
time.sleep(0.3)
out(f"[start-gate] loaded; NO rt/lowcmd until {gate} is touched AFTER this line")
status("loaded"); status("pose-ok")
time.sleep(30)
'''


class Conn:
    def connected(self):
        return True


@pytest.mark.parametrize("mode", ["good", "bad_ramp"])
def test_wait_for_fake_deploy(lay, tmp_path, mode, monkeypatch):
    script = tmp_path / "g1_deploy_onnx_ref_fake.py"
    script.write_text(FAKE)
    gate, log = str(tmp_path / "gate"), str(tmp_path / "sonic.log")
    open(log, "w").close()
    r = g.Runner(lay, ZeroPolicy(), g.ReplayLink(concat(lying(0, 1.0)), can_command=True), live=True, verbose=False,
                 gate_file=gate, sonic_log=log)
    env = dict(os.environ, SONIC_START_GATE_FILE=gate, SONIC_STANDING_START_RAMP_S="0.5" if mode == "good" else "9")
    p = subprocess.Popen([sys.executable, str(script), log, mode], env=env)
    import sonic_start
    real = sonic_start.deploy_env_check
    monkeypatch.setattr(sonic_start, "deploy_env_check", lambda gf: real(gf, pids=[p.pid]))
    try:
        why = g.wait_for_deploy(r, gate, Conn(), timeout_s=15.0)
    finally:
        p.kill()
        p.wait()
    if mode == "good":
        assert why is None and r.deploy_status_last() == "pose-ok"
    else:
        assert why is not None and "exited (2)" in why and "fix the SONIC_" in why
