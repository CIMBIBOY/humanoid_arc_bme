#!/usr/bin/env python3
"""One-trip robot self-test: collects the data of docs/ROBOT_TEST_PLAN.md in one go and writes one report. Python 3.10, standard library only.

    python3 robot_selftest.py --url http://ROBOT:8080 --token TOKEN --out selftest_20261203            # phases A and B
    python3 robot_selftest.py ... --phases A                                                           # read-only, nothing moves, nothing is armed
    python3 robot_selftest.py ... --phases A,B,C --walk-s 6 --speed 0.25                               # + a short supervised walk

Phases
  A  READ-ONLY: status + preflight, control-loop rate over 60 s, CPU / temperatures, what the lidar guard sees (40 snapshots), the pose / map
     (availability, voxels, pose jitter while standing). Never arms, never sends a motion command.
  B  ARMED, STANDING (commands are always zero): arm, deadman (a 0.5 s heartbeat gap must give NO HEARTBEAT and stay armed; motion must stay refused
     until a released heartbeat; a 10 s gap must disarm after about inhibit_max_s with deadman_timeout), the STOP, disarm. Needs ENTER.
  C  WALK (only with --phases C): arms, holds HOLD-TO-RUN for --walk-s seconds at --speed m/s straight ahead, releases, disarms. Needs ENTER twice.
     Robot on the gantry / safety line, a person at the physical stop, the way ahead clear.

Safety of the script itself: it only uses the same HTTP API as the web page (the page's arm / heartbeat / stop calls); every phase ends with a
disarm; any error, Ctrl-C or answer it does not understand sends STOP first. It never sends a nonzero command outside phase C. The token goes only
into the Authorization header and is NOT written to any file.
Output: OUT/report.txt (PASS / FAIL / INFO lines), OUT/report.json, OUT/guard_capture.json. Send the whole folder and the robot's run folder.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
import time
import urllib.error
import urllib.request

CLIENT = "selftest-" + str(int(time.time()))[-6:]


class Robot:
    def __init__(self, url: str, token: str):
        self.url, self.token, self.seq = url.rstrip("/"), token, int(time.time() * 1000)

    def call(self, path: str, body=None, timeout: float = 3.0):
        h = {"Authorization": "Bearer " + self.token, "X-Client": CLIENT}
        data = None
        if body is not None:
            data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
        r = urllib.request.Request(self.url + path, data=data, headers=h, method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
        except (urllib.error.URLError, OSError, ValueError) as e:
            return 0, {"error": str(e)}

    def hb(self, held: bool = False, vx: float = 0.0, wz: float = 0.0):
        self.seq += 1
        return self.call("/api/heartbeat", {"mode": "teleop", "vx": vx, "vy": 0.0, "wz": wz, "held": held, "seq": self.seq}, timeout=1.0)

    def status(self) -> dict:
        c, d = self.call("/api/status", timeout=2.0)
        return d if c == 200 and isinstance(d, dict) else {}

    def stop(self):
        for _ in range(3):
            c, _d = self.call("/api/stop", {}, timeout=1.0)
            if c == 200:
                return True
        return False


class Report:
    def __init__(self):
        self.lines, self.data = [], {}

    def add(self, kind: str, name: str, text: str = "", **data):
        self.lines.append(f"{kind:5s} {name}: {text}")
        print(self.lines[-1], flush=True)
        if data:
            self.data[name] = data


def sup(s: dict) -> dict:
    return (s.get("supervisor") or {}) if isinstance(s, dict) else {}


def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, int(q * len(a)))] if a else None


# ------------------------------------------------------------------------------------------------------------ phase A
def phase_a(R: Robot, rep: Report, out: str, loop_s: float, n_guard: int, min_loop_hz_default: float = 40.0):
    s = R.status()
    if not s:
        rep.add("FAIL", "A0.status", "no answer from /api/status (URL, token, server running?)")
        return False
    sv = sup(s)
    rep.add("INFO", "A0.state", f"state={sv.get('state')} controller={sv.get('controller')} deadman_action={sv.get('deadman_action')} deadman_timeout_s={sv.get('deadman_timeout_s')} "
                               f"inhibit_max_s={sv.get('inhibit_max_s')} loop_hz_min={s.get('loop_hz_min')}")
    rep.add("PASS" if sv.get("deadman_action") == "inhibit" else "FAIL", "A0.deadman_action", f"is {sv.get('deadman_action')!r}, wanted 'inhibit' (patch applied? config/robot_runtime.yaml?)")
    pre = s.get("preflight") or s.get("checks") or []
    bad = [c for c in pre if isinstance(c, dict) and c.get("status") not in ("ok", "pass", None)]
    rep.add("PASS" if s.get("preflight_green") else "INFO", "A0.preflight", f"green={s.get('preflight_green')} not-ok: " + "; ".join(f"{c.get('name')}={c.get('status')} ({c.get('detail')})" for c in bad)[:600], checks=pre)
    # control loop
    hz, age, st_age, t0 = [], [], [], time.time()
    while time.time() - t0 < loop_s:
        d = R.status()
        if d.get("loop_hz") is not None:
            hz.append(float(d["loop_hz"]))
        if d.get("loop_age_ms") is not None:
            age.append(float(d["loop_age_ms"]))
        if d.get("state_age_ms") is not None:
            st_age.append(float(d["state_age_ms"]))
        time.sleep(0.5)
    if hz:
        lo = float(s.get("loop_hz_min") or min_loop_hz_default)
        rep.add("PASS" if st.mean(hz) >= max(lo, 45.0) else "FAIL" if st.mean(hz) < lo else "INFO", "A1.loop_hz",
                f"mean {st.mean(hz):.1f}  min {min(hz):.1f}  p5 {pct(hz, 0.05):.1f}  max {max(hz):.1f} Hz over {loop_s:.0f} s (wanted >= 45; the UI refuses below {lo:.0f}); "
                f"loop_age p95 {pct(age, 0.95)} ms, state_age p95 {pct(st_age, 0.95)} ms", hz=hz[::4])
    else:
        rep.add("FAIL", "A1.loop_hz", "status has no loop_hz")
    c, res = R.call("/api/resources", timeout=3.0)
    if c == 200 and isinstance(res, dict) and not res.get("pending"):
        rep.add("INFO", "A2.cpu", f"cpu_pct per core {res.get('cpu_pct')}  temps_c {res.get('temps_c')}", resources=res)
    else:
        rep.add("INFO", "A2.cpu", f"/api/resources: {c}")
    # guard
    snaps = []
    for _ in range(n_guard):
        c, d = R.call("/api/lidar3d?max=3000", timeout=3.0)
        if c == 200 and isinstance(d, dict):
            d["wall"] = time.time()
            snaps.append(d)
        elif c == 404:
            rep.add("FAIL", "A3.guard", "/api/lidar3d: 404 (no lidar guard configured, or the patch is not applied)")
            break
        time.sleep(0.4)
    if snaps:
        with open(os.path.join(out, "guard_capture.json"), "w") as fh:
            json.dump({"snapshots": snaps}, fh)
        fw = [x["fwd"]["distance"] for x in snaps if x.get("fwd") and x["fwd"].get("distance") is not None]
        rr = [x["rear"]["distance"] for x in snaps if x.get("rear") and x["rear"].get("distance") is not None]
        ign = [x.get("ignored_near_count", 0) for x in snaps]
        stale = sum(1 for x in snaps if x.get("stale"))
        ages = [x["age_s"] for x in snaps if x.get("age_s") is not None]
        used = [p for x in snaps for p in ((x.get("fwd") or {}).get("used") or [])]
        where = ""
        if used:
            mx = [p[0] / 100 for p in used]; my = [p[1] / 100 for p in used]; mz = [p[2] / 100 for p in used]
            where = f"  forward 'used' returns: x {min(mx):.2f}..{max(mx):.2f} y {min(my):.2f}..{max(my):.2f} z {min(mz):.2f}..{max(mz):.2f} m"
        rep.add("PASS" if not fw else "FAIL", "A3.guard_forward",
                f"{len(fw)}/{len(snaps)} snapshots have a forward reading" + (f" (median {st.median(fw):.2f} m, min {min(fw):.2f} m)" if fw else " (clear)") + where
                + "  <- with nobody in front, a reading is a phantom: see where the points are (own arms: x~0.4, z 0.4-0.9; one fixed point = mount error)")
        rep.add("INFO", "A3.guard_rear", f"{len(rr)}/{len(snaps)} snapshots have a rear reading" + (f" (median {st.median(rr):.2f} m)" if rr else ""))
        rep.add("INFO", "A3.guard_scan", f"scan age median {st.median(ages) if ages else None} s, stale snapshots {stale}, returns ignored inside min_range: median {st.median(ign)}, zone {snaps[0].get('zone')}")
    # pose / map
    c, m = R.call("/api/map?since=-1&radius=12", timeout=4.0)
    if c == 200 and isinstance(m, dict):
        poses = []
        for _ in range(20):
            c2, m2 = R.call("/api/map?since=999999999&radius=2", timeout=3.0)
            p = (m2 or {}).get("pose") if c2 == 200 and isinstance(m2, dict) else None
            if p:
                poses.append((p["x"], p["y"], p["yaw"], p.get("sigma_m"), p.get("healthy")))
            time.sleep(0.5)
        pm = m.get("pose") or {}
        jit = (st.pstdev([p[0] for p in poses]) ** 2 + st.pstdev([p[1] for p in poses]) ** 2) ** 0.5 if len(poses) > 3 else None
        rep.add("PASS" if (pm.get("healthy") and (jit is None or jit < 0.05)) else "INFO", "A4.pose_map",
                f"map ON: voxels {m.get('voxels')} pose healthy={pm.get('healthy')} sigma={pm.get('sigma_m')} fixes={m.get('pose_fixes')}; standing jitter {None if jit is None else round(jit, 3)} m over {len(poses)} samples",
                voxels=m.get("voxels"))
    else:
        rep.add("INFO", "A4.pose_map", f"/api/map: {c} -> the map service is OFF on this run (G1_NO_MAP=1 / mapping false in config/sonic.yaml): run phase A again with the map ON and compare A1.loop_hz")
    return True


# ------------------------------------------------------------------------------------------------------------ phase B
def arm(R: Robot, rep: Report, name: str) -> bool:
    for _ in range(10):                                   # the preflight needs a fresh heartbeat stream to go green
        R.hb(False)
        time.sleep(0.12)
    c, r = R.call("/api/arm/request", {})
    if c != 200 or not isinstance(r, dict) or "type_this" not in r:
        rep.add("FAIL", name, f"arm request refused: {c} {r}")
        return False
    c, r2 = R.call("/api/arm/confirm", {"text": r["type_this"]})
    ok = c == 200 and isinstance(r2, dict) and r2.get("ok")
    rep.add("PASS" if ok else "FAIL", name, "armed" if ok else f"arm refused: {r2}")
    return bool(ok)


def hold_beats(R: Robot, seconds: float, held: bool, vx: float = 0.0):
    t0 = time.time()
    while time.time() - t0 < seconds:
        R.hb(held, vx)
        time.sleep(0.1)


def phase_b(R: Robot, rep: Report, gap_s: float, long_gap_s: float):
    if not arm(R, rep, "B1.arm"):
        return False
    try:
        hold_beats(R, 2.0, False)                         # neutral: need_neutral cleared
        s = sup(R.status())
        rep.add("PASS" if (s.get("state") == "armed" and not s.get("need_neutral")) else "FAIL", "B2.neutral", f"state={s.get('state')} need_neutral={s.get('need_neutral')}")
        hold_beats(R, 1.0, True, 0.0)                     # 'held' with a ZERO command: nothing can move
        # B3: a short heartbeat gap. No heartbeats for gap_s, then look.
        t0 = time.time()
        seen, state_during = False, None
        while time.time() - t0 < gap_s:
            s = sup(R.status())
            seen = seen or bool(s.get("inhibited"))
            state_during = s.get("state")
            time.sleep(0.05)
        rep.add("PASS" if (seen and state_during == "armed") else "FAIL", "B3.gap_inhibits", f"{gap_s:.1f} s without heartbeat: inhibited seen={seen}, state={state_during} (wanted inhibited, still armed)")
        R.hb(True, 0.0)                                   # heartbeats are back, input still HELD
        s = sup(R.status())
        rep.add("PASS" if s.get("need_neutral") else "FAIL", "B4.no_resume_while_held", f"after the gap with the input still held: need_neutral={s.get('need_neutral')} (wanted True: motion refused)")
        R.hb(False, 0.0)
        s = sup(R.status())
        rep.add("PASS" if (not s.get("need_neutral") and s.get("state") == "armed") else "FAIL", "B5.released_clears", f"after a released heartbeat: need_neutral={s.get('need_neutral')} state={s.get('state')}")
        # B6: the long gap must disarm with deadman_timeout after about inhibit_max_s
        mx = float(s.get("inhibit_max_s") or 8.0)
        t0, why, t_dis = time.time(), None, None
        while time.time() - t0 < long_gap_s:
            d = sup(R.status())
            if d.get("state") == "disarmed":
                why, t_dis = d.get("reason"), time.time() - t0
                break
            time.sleep(0.1)
        ok = t_dis is not None and why == "deadman_timeout" and mx - 1.5 <= t_dis <= mx + 3.0
        rep.add("PASS" if ok else "FAIL", "B6.long_gap_disarms", f"no heartbeat for up to {long_gap_s:.0f} s: disarmed after {t_dis if t_dis is None else round(t_dis, 1)} s reason={why} (wanted about {mx:.0f} s, deadman_timeout)")
        # B7: STOP
        if arm(R, rep, "B7.rearm"):
            hold_beats(R, 1.0, False)
            t0 = time.time()
            ok = R.stop()
            s = sup(R.status())
            rep.add("PASS" if (ok and s.get("state") == "disarmed" and s.get("stop_latched")) else "FAIL", "B8.stop", f"STOP answered={ok} in {1000 * (time.time() - t0):.0f} ms; state={s.get('state')} latched={s.get('stop_latched')}")
            R.call("/api/reset_stop", {})
    finally:
        R.call("/api/disarm", {})
    return True


# ------------------------------------------------------------------------------------------------------------ phase C
def phase_c(R: Robot, rep: Report, walk_s: float, speed: float):
    if speed > 0.35 or walk_s > 12:
        rep.add("FAIL", "C0.limits", "refusing: --speed above 0.35 m/s or --walk-s above 12 s for the self-test")
        return False
    if not arm(R, rep, "C1.arm"):
        return False
    try:
        hold_beats(R, 2.0, False)
        print(f"WALKING straight at {speed} m/s for {walk_s} s. Keep the hand at the physical stop.", flush=True)
        t0, samples = time.time(), []
        while time.time() - t0 < walk_s:
            c, _ = R.hb(True, speed)
            s = R.status()
            sv = sup(s)
            samples.append({"t": round(time.time() - t0, 2), "hb": c, "state": sv.get("state"), "loop_hz": s.get("loop_hz"), "obstacle": (s.get("obstacle") or {}).get("reason"),
                            "tilt_deg": s.get("tilt_deg"), "inhibited": sv.get("inhibited")})
            if sv.get("state") != "armed":
                rep.add("FAIL", "C2.walk", f"left the armed state at {time.time() - t0:.1f} s: {sv.get('state')} / {sv.get('reason')}")
                break
            time.sleep(0.1)
        hold_beats(R, 1.5, False)
        tl = [x["tilt_deg"] for x in samples if x.get("tilt_deg") is not None]
        rep.add("PASS" if (samples and all(x["state"] == "armed" for x in samples)) else "FAIL", "C2.walk",
                f"{len(samples)} samples, stayed armed={all(x['state'] == 'armed' for x in samples)}, tilt max {max(tl) if tl else None}, obstacle reasons {sorted(set(str(x['obstacle']) for x in samples))}", samples=samples)
    finally:
        R.stop()
        R.call("/api/reset_stop", {})
        R.call("/api/disarm", {})
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--phases", default="A,B")
    ap.add_argument("--out", default="selftest_out")
    ap.add_argument("--loop-s", type=float, default=60.0)
    ap.add_argument("--guard-n", type=int, default=40)
    ap.add_argument("--gap-s", type=float, default=0.5)
    ap.add_argument("--long-gap-s", type=float, default=14.0)
    ap.add_argument("--walk-s", type=float, default=6.0)
    ap.add_argument("--speed", type=float, default=0.25)
    ap.add_argument("--yes", action="store_true", help="do not wait for ENTER (only for the bench / simulator)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R, rep, phases = Robot(a.url, a.token), Report(), [p.strip().upper() for p in a.phases.split(",")]
    rep.add("INFO", "run", f"started {time.strftime('%Y-%m-%d %H:%M:%S')} phases={phases} url={a.url}")
    try:
        if "A" in phases:
            if not phase_a(R, rep, a.out, a.loop_s, a.guard_n):
                return 2
        if "B" in phases:
            if not a.yes:
                input("PHASE B arms the robot (standing, zero commands). Robot on the gantry / safety line, person at the physical stop. ENTER = go, Ctrl-C = cancel: ")
            phase_b(R, rep, a.gap_s, a.long_gap_s)
        if "C" in phases:
            if not a.yes:
                input(f"PHASE C WALKS the robot {a.speed} m/s for {a.walk_s} s straight ahead. Way clear, gantry / safety line, hand at the stop. ENTER = go: ")
                input("Last chance: ENTER again to walk, Ctrl-C to cancel: ")
            phase_c(R, rep, a.walk_s, a.speed)
    except KeyboardInterrupt:
        rep.add("FAIL", "run", "interrupted: sending STOP")
    except Exception as e:  # noqa: BLE001 - whatever happened, the robot must be stopped
        rep.add("FAIL", "run", f"error {type(e).__name__}: {e}: sending STOP")
    finally:
        R.stop()
        R.call("/api/disarm", {})
        rep.add("INFO", "run", f"finished {time.strftime('%H:%M:%S')}; STOP + disarm sent at the end")
        with open(os.path.join(a.out, "report.txt"), "w") as fh:
            fh.write("\n".join(rep.lines) + "\n")
        with open(os.path.join(a.out, "report.json"), "w") as fh:
            json.dump({"lines": rep.lines, "data": rep.data}, fh, default=str)
        print(f"report: {a.out}/report.txt")
    return 0 if not any(line.startswith("FAIL") for line in rep.lines) else 1


if __name__ == "__main__":
    sys.exit(main())
