"""Edge cases of patch v3's SONIC_* validation block, compiled from the patch text itself (not a copy): every added line between the
'parse + validate' marker and the end of that block is pasted into a stub class and run with g++ under many environments.
The rest of the deploy (DDS, TensorRT, threads) is not involved: this tests only the parsing / fail-closed rules.
Run: python -m pytest standup/handover/tests -q   (skips without g++)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

PATCH = Path(__file__).resolve().parents[3] / "deploy" / "sonic_patches" / "sonic_standing_start_v3.patch"
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")


def _block():
    lines = [ln[1:] for ln in PATCH.read_text().splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    i = next(k for k, ln in enumerate(lines) if "parse + validate every SONIC_* variable FIRST" in ln)
    j = next(k for k in range(i + 1, len(lines)) if lines[k] == "      }")
    return "\n".join(lines[i + 1:j + 1])


STUB = r"""
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
struct T {
  bool standing_start_ = false; std::string ss_gate_; double ss_gate_timeout_ = 0.0; double duration_ = 3.0;
  [[noreturn]] void SsFail(int code, const std::string& why) { std::cout << "ERROR: " << why << std::endl; std::_Exit(code); }
  void run() {
%s
  }
};
int main() { T t; t.run(); std::cout << "OK duration=" << t.duration_ << " standing=" << t.standing_start_ << " timeout=" << t.ss_gate_timeout_ << std::endl; return 0; }
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    d = tmp_path_factory.mktemp("cfg")
    src = d / "cfg.cpp"
    src.write_text(STUB % _block())
    out = d / "cfg"
    r = subprocess.run(["g++", "-std=c++17", "-O1", "-o", str(out), str(src)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def run(exe, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("SONIC_")}
    e.update({"SONIC_" + k: v for k, v in env.items()})
    r = subprocess.run([str(exe)], capture_output=True, text=True, env=e)
    return r.returncode, r.stdout


G, R, T = "START_GATE_FILE", "STANDING_START_RAMP_S", "START_GATE_TIMEOUT_S"


@pytest.mark.parametrize("env, code", [
    ({}, 0),                                            # no variable: stock behaviour (a hanging robot)
    ({G: "/tmp/g"}, 2),                                 # gate without ramp: the stock ramp would fold a standing robot
    ({G: "", R: "0.5"}, 2),                             # empty gate path
    ({G: "/tmp/g", R: "0.5"}, 0),
    ({G: "/tmp/g", R: "3.0"}, 0),
    ({G: "/tmp/g", R: "0.4999"}, 2), ({G: "/tmp/g", R: "3.0001"}, 2), ({G: "/tmp/g", R: ""}, 2), ({G: "/tmp/g", R: "abc"}, 2),
    ({G: "/tmp/g", R: "nan"}, 2), ({G: "/tmp/g", R: "inf"}, 2), ({G: "/tmp/g", R: "-0.5"}, 2), ({G: "/tmp/g", R: "0.5 "}, 2),
    ({G: "/tmp/g", R: "0,5"}, 2), ({G: "/tmp/g", R: "0.5x"}, 2), ({G: "/tmp/g", R: "1e9"}, 2),
    ({G: "/tmp/g", R: "0.5", T: "0"}, 2), ({G: "/tmp/g", R: "0.5", T: "-1"}, 2), ({G: "/tmp/g", R: "0.5", T: "abc"}, 2),
    ({G: "/tmp/g", R: "0.5", T: "nan"}, 2), ({G: "/tmp/g", R: "0.5", T: "1e999"}, 2), ({G: "/tmp/g", R: "0.5", T: ""}, 2),
    ({G: "/tmp/g", R: "0.5", T: "30"}, 0),
    ({R: "0.2"}, 2),                                    # ramp alone is validated too
    ({T: "0"}, 2),                                      # timeout alone is validated too
])
def test_config_fail_closed(exe, env, code):
    rc, out = run(exe, **env)
    assert rc == code, out


def test_odd_but_accepted_spellings(exe):
    """strtod accepts leading blanks and hex floats: ' 0.5' and '0x1p-1' both parse to 0.5 s. Harmless; the runner's own
    environ check (sonic_start.deploy_env_check) uses float(), which accepts the same strings."""
    assert run(exe, **{G: "/tmp/g", R: " 0.5"})[0] == 0
    rc, out = run(exe, **{G: "/tmp/g", R: "0x1p-1"})
    assert rc == 0 and "duration=0.5" in out


def test_mode_without_gate_is_the_ungated_standing_start(exe):
    rc, out = run(exe, **{R: "0.5"})
    assert rc == 0 and "standing=1" in out
