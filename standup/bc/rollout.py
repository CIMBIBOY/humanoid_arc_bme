"""Closed-loop episodes in gsim for the expert (scripted player) and the BC student, with DART-style noise on the executed
targets, expert labels at every visited state, and the evaluation / smoothness / hand-over-gate metrics.

The success definition, the randomisation and the episode length are those of scripted/evaluate.py (episode()); with
model=None and sigma=0 this reproduces evaluate.py trial by trial (tests/test_rollout_equiv.py, run manually: see README).
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402  (also puts scripted/ and policy/ on sys.path)
from gsim import Sim, EFF, KP0 as GKP0, KD0 as GKD0  # noqa: E402
from opt_stage import sample_cond  # noqa: E402
from player_core import Player, load_traj, LO, HI, MAX_RATE  # noqa: E402
from evaluate import VEL_LIM  # noqa: E402

TRAJ = str(C.STANDUP / "scripted" / "traj" / "getup_v9.npz")
assert np.allclose(GKP0, C.KP0) and np.allclose(GKD0, C.KD0)


def eval_conditions(seed, n):
    """The (cond, yaw) sequence of `evaluate.py --seed seed --trials n` (same rng consumption)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = sample_cond(rng)
        out.append((c, float(rng.uniform(-math.pi, math.pi))))
    return out


def train_condition(run_id, k):
    rng = np.random.default_rng([int(run_id), int(k)])
    c = sample_cond(rng)
    return c, float(rng.uniform(-math.pi, math.pi))


def group_gain(kp_over_kp0):
    """per-joint kp multiplier -> group multiplier (mean over the group)."""
    return np.array([kp_over_kp0[C.GROUP_OF == g].mean() for g in range(C.NG)])


def _runner_gate_step(state, dq, q, gyro, tilt, z):
    """runner FinishedCheck (DoneCfg defaults) for one tick -> good flag."""
    state["f"] = dq.copy() if state["f"] is None else state["f"] + 0.2 * (dq - state["f"])
    f = state["f"]
    return bool(tilt <= 3.0 and np.linalg.norm(gyro) <= 0.25 and np.abs(f[:15]).max() <= 0.3 and np.abs(f[15:]).max() <= 0.6
                and z >= 0.70 and np.abs(q[:12] - C.Q0[:12]).max() <= 0.15)


def run_episode(cond, yaw, traj, model=None, sigma=0.0, noise_seed=0, hold=C.HOLD_S, record=False, rho=0.8, honor_abort=True):
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    pl = Player(traj)                                  # the expert: always run (labels; the actor itself when model is None)
    ob = C.ObsBuilder(model.H if model else 3, model.use_phase if model else True)
    nrng = np.random.default_rng(noise_seed)
    nz = np.zeros(29)
    pl.start(sim.q(), 0.0)
    T = traj["t_end"] * (1 + int(traj.get("retry_max", 0))) + hold
    n = int(round(T / 0.02))
    prev_tgt, prev_gain = None, None
    t_done = None
    L = {k: [] for k in ("z", "tilt", "jv", "gyro", "tgt", "gain", "vr", "sat", "any_sat", "gate_task", "gate_run", "done")}
    rec = {k: [] for k in ("frame", "phase", "label_t", "label_g")} if record else None
    gs = {"f": None}
    abort_first, mism = None, 0
    ok_loop = True
    for i in range(n):
        t = i * 0.02
        q, dq = sim.q(), sim.dq()
        quat, gyro = sim.d.qpos[3:7].copy(), sim.gyro()
        obs = ob.update(q, dq, quat, gyro, prev_tgt, prev_gain)
        if prev_tgt is None:
            prev_tgt = q.copy()
            prev_gain = C.GAIN_INIT.copy()
        pl.prev_cmd = prev_tgt.copy()                     # the expert's rate limit is relative to what was really sent
        cmd = pl.step(t, q, dq, quat, gyro)
        if cmd["abort"] and abort_first is None:
            abort_first = (i, cmd["abort"])
        if cmd["row"] != min(ob.clock.k, traj["T"] - 1):
            mism += 1
        lab_t, lab_g = cmd["q"], group_gain(cmd["kp"] / GKP0)
        if rec is not None:
            rec["frame"].append(obs[(ob.H - 1) * C.FRAME_DIM: ob.H * C.FRAME_DIM])
            rec["phase"].append([ob.clock.t, ob.clock.retries])
            rec["label_t"].append(lab_t.astype(np.float32))
            rec["label_g"].append(lab_g.astype(np.float32))
        if model is None:
            tgt, kp_m, kd_m = cmd["q"], cmd["kp"] / GKP0, cmd["kd"] / GKD0
            g_exec = lab_g
        else:
            raw_t, raw_g = model.raw(obs)
            tgt, kp, kd, g_exec = C.postprocess(raw_t, raw_g, prev_tgt)
            kp_m, kd_m = kp / GKP0, kd / GKD0
        if model is None and cmd["abort"] and honor_abort:
            ok_loop = False                                 # evaluate.py stops at the player's abort
            break
        if sigma > 0:
            nz = rho * nz + math.sqrt(1 - rho * rho) * sigma * nrng.standard_normal(29)
            tgt = np.clip(tgt + nz, LO, HI)
            tgt = np.clip(tgt, prev_tgt - MAX_RATE, prev_tgt + MAX_RATE)
        sim.step(tgt, gain=kp_m, dgain=kd_m)
        prev_tgt, prev_gain = tgt.copy(), g_exec
        dqn = sim.dq()
        qn = sim.q()
        tilt, z, gy = sim.tilt_deg(), sim.pelvis_z(), sim.gyro()
        L["z"].append(z)
        L["tilt"].append(tilt)
        L["jv"].append(float(np.abs(dqn).max()))
        L["gyro"].append(float(np.linalg.norm(gy)))
        L["tgt"].append(tgt)
        L["gain"].append(g_exec)
        L["vr"].append(float(np.max(np.abs(dqn) / VEL_LIM)))
        fr = np.abs(sim.tau) / EFF
        L["sat"].append(float((fr >= 0.95).mean()))
        L["any_sat"].append(bool((fr >= 0.95).any()))
        L["gate_task"].append(bool(tilt < 3 and np.linalg.norm(gy) < 0.25 and np.abs(dqn).max() < 0.25 and z >= 0.70
                                   and np.abs(qn[:12] - C.Q0[:12]).max() <= 0.15))
        L["gate_run"].append(_runner_gate_step(gs, dqn, qn, gy, tilt, z))
        done = cmd["done"] if model is None else ob.clock.done
        L["done"].append(done)
        if done and t_done is None:
            t_done = t
        if t_done is not None and t >= t_done + hold - 1e-9:
            n = i + 1
            break
    z, tilt, jv = (np.array(L[k]) for k in ("z", "tilt", "jv"))
    k3 = int(3.0 / 0.02)
    ok = bool(ok_loop and len(z) == n and len(z) >= k3 and (z[-k3:] >= 0.73).all() and (tilt[-k3:] < 10).all() and jv[-25:].max() < 0.5)
    res = {"ok": ok, "z_end": float(z[-1]), "tilt_end": float(tilt[-1]), "retries": ob.clock.retries,
           "abort": abort_first[1] if abort_first else None, "abort_tick": abort_first[0] if abort_first else None,
           "clock_mismatch": mism, "t_total": len(z) * 0.02, "friction": cond["rand"].get("friction", 1.0),
           "dmass": cond["rand"].get("dmass", 0.0), "delay": cond["rand"].get("delay_steps", 0)}
    res.update(smoothness(L, t_done))
    if rec is not None:
        res["rec"] = {k: np.array(v) for k, v in rec.items()}
    return res


def _gate_time(flags, done_flags):
    """seconds from the plan end to the first tick at which the flag held for 25 consecutive ticks (None = never)."""
    f = np.asarray(flags, bool)
    d = np.asarray(done_flags, bool)
    if not d.any():
        return None
    i0 = int(np.argmax(d))
    run = 0
    for j in range(len(f)):
        run = run + 1 if f[j] else 0
        if run >= 25 and j >= i0:
            return (j - i0) * 0.02
    return None


def smoothness(L, t_done):
    tg = np.array(L["tgt"])
    d1 = np.abs(np.diff(tg, axis=0))
    d2 = np.diff(tg, n=2, axis=0)
    d3 = np.diff(tg, n=3, axis=0)
    g = np.array(L["gain"])
    dg = np.abs(np.diff(g, axis=0))
    i_done = int(np.argmax(L["done"])) if any(L["done"]) else len(tg) - 1
    return {"rate_max": float(d1.max()), "rate_p99": float(np.percentile(d1, 99)),
            "acc_rms": float(np.sqrt((d2 ** 2).mean())), "jerk_rms": float(np.sqrt((d3 ** 2).mean())),
            "acc_rms_hold": float(np.sqrt((d2[i_done:] ** 2).mean())) if len(d2) > i_done else float("nan"),
            "gain_step_max": float(dg.max()),
            "vel_ratio_max": float(max(L["vr"])), "vel_over_0.9": bool(max(L["vr"]) > 0.9),
            "sat_frac": float(np.mean(L["sat"])), "any_sat_frac": float(np.mean(L["any_sat"])),
            "gate_task_t": _gate_time(L["gate_task"], L["done"]), "gate_run_t": _gate_time(L["gate_run"], L["done"])}


def summarize(results):
    n = len(results)
    ok = sum(r["ok"] for r in results)
    gt = [r["gate_task_t"] for r in results]
    gr = [r["gate_run_t"] for r in results]
    okr = [r for r in results if r["ok"]]

    def med(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None

    def mean(key, rs=results):
        return float(np.mean([r[key] for r in rs])) if rs else None

    return {"n": n, "ok": ok, "rate": ok / n, "gate_task": sum(x is not None for x in gt), "gate_run": sum(x is not None for x in gr),
            "gate_task_delay_med": med(gt), "gate_run_delay_med": med(gr),
            "rate_max_p99ep": float(np.percentile([r["rate_max"] for r in results], 99)),
            "rate_p99_mean": mean("rate_p99"), "acc_rms_mean": mean("acc_rms"), "jerk_rms_mean": mean("jerk_rms"),
            "acc_rms_hold_mean": float(np.nanmean([r["acc_rms_hold"] for r in results])),
            "gain_step_max": float(max(r["gain_step_max"] for r in results)),
            "vel_ratio_max": float(max(r["vel_ratio_max"] for r in results)), "vel_over_0.9": sum(r["vel_over_0.9"] for r in results),
            "sat_frac_mean": mean("sat_frac"), "any_sat_frac_mean": mean("any_sat_frac"),
            "retried": sum(r["retries"] > 0 for r in results), "clock_mismatch": sum(r["clock_mismatch"] for r in results),
            "env_abort": sum(r["abort"] is not None for r in results)}
