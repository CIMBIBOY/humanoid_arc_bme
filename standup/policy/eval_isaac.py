"""Evaluate a trained get-up policy in Isaac (assist force OFF, domain randomisation and observation noise ON).

    ./run_kit.sh NAME eval_isaac.py --policy logs/rsl_rl/RUN/policy.pt --num_envs 200 --prone 0.0 --seconds 10 --out logs/eval_X

One episode per env (all start together). Success (same rule as mj_sim.judge): during the last 3 s pelvis z stays in
[0.70, 0.86], torso tilt < 15 deg, mean |joint vel| < 0.3 rad/s, and at the end every leg joint is within 0.15 rad of
SONIC's default angle. Also records peak torque fraction, peak non-foot contact force and the time to first stand.
Writes OUT.json (per-episode + summary) and OUT_traj.npy (root pose + joints of the first 6 envs) for rendering.
"""
import argparse
import builtins
import functools
import json
import math
import sys
from pathlib import Path

builtins.print = functools.partial(builtins.print, flush=True)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--num_envs", type=int, default=200)
ap.add_argument("--prone", type=float, default=0.0)
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--seed", type=int, default=123)
ap.add_argument("--no_noise", action="store_true")
ap.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from standup import mdp  # noqa: E402
from standup import robot_params as P  # noqa: E402
from standup.env_cfg import G1StandupEnvCfg  # noqa: E402

cfg = G1StandupEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.seed = args.seed
cfg.actions.joints.assist_init = 0.0
cfg.episode_length_s = args.seconds + 5.0  # no time-out reset inside the evaluated window
cfg.events.reset_lying.params["prone_prob"] = args.prone
cfg.curriculum.assist = None
if args.no_noise:
    cfg.observations.policy.enable_corruption = False
env = ManagerBasedRLEnv(cfg=cfg)
env.assist_scale = 0.0
policy = torch.jit.load(args.policy, map_location=env.device)
policy.eval()
r = env.scene["robot"]
jids = env._standup_jids
default = torch.tensor(P.DEFAULT_ANGLES, device=env.device)
effort = torch.tensor(P.EFFORT, device=env.device, dtype=torch.float32)
cs = env.scene.sensors["contact_forces"]
nonfoot = [i for i, n in enumerate(cs.body_names) if "ankle_roll" not in n]

obs, _ = env.reset()
steps = int(args.seconds / P.CONTROL_DT)
N = env.num_envs
Z = torch.zeros(steps, N, device=env.device)
UP = torch.zeros_like(Z)
JV = torch.zeros_like(Z)
tau_peak = torch.zeros(N, device=env.device)
f_peak = torch.zeros(N, device=env.device)
traj = []
layout_checked = False
with torch.inference_mode():
    for i in range(steps):
        a = policy(obs["policy"])
        obs, _, term, trunc, _ = env.step(a)
        if not layout_checked and i == 3:
            # history layout check: the newest frame of the 'actions' term must equal the action just sent
            o = obs["policy"][0]
            per = [3, 3, 29, 29, 29]
            off = sum(per[:4]) * P.HISTORY
            newest = o[off + (P.HISTORY - 1) * 29: off + P.HISTORY * 29]
            print("[eval] layout check |newest action - sent action| =",
                  float((newest - a[0].clamp(-P.ACTION_CLIP, P.ACTION_CLIP)).abs().max()))
            layout_checked = True
        Z[i] = mdp.pelvis_z(env)
        UP[i] = mdp.torso_up(env)
        JV[i] = r.data.joint_vel.torch[:, jids].abs().mean(dim=1)
        tau_peak = torch.max(tau_peak, (r.data.applied_torque.torch[:, jids].abs() / effort).max(dim=1).values)
        f = torch.norm(cs.data.net_forces_w.torch[:, nonfoot], dim=-1).max(dim=1).values
        f_peak = torch.max(f_peak, f)
        traj.append(torch.cat([r.data.root_pos_w.torch[:6] - env.scene.env_origins[:6], r.data.root_quat_w.torch[:6],
                               r.data.joint_pos.torch[:6][:, jids]], dim=-1).cpu().numpy())
        if (term | trunc).any():
            print("[eval] WARNING: reset inside the window at step", i, int((term | trunc).sum()))
legerr = (r.data.joint_pos.torch[:, jids][:, :12] - default[:12]).abs().max(dim=1).values
n = int(3.0 / P.CONTROL_DT)
cos15 = math.cos(math.radians(15))
ok = ((Z[-n:] > 0.70).all(0) & (Z[-n:] < 0.86).all(0) & (UP[-n:] > cos15).all(0) & (JV[-n:].mean(0) < 0.3) & (legerr < 0.15))
stood = (Z > 0.70) & (UP > 0.95)
t_up = torch.where(stood.any(0), stood.float().argmax(0).float() * P.CONTROL_DT, torch.full((N,), float("nan"), device=env.device))
k10 = int(10.0 / P.CONTROL_DT)
# stay check (when run longer than 10 s): from t = 10 s to the end pelvis z > 0.65 and torso tilt < 25 deg every step
stay = ((Z[k10:] > 0.65).all(0) & (UP[k10:] > math.cos(math.radians(25))).all(0)) if steps > k10 + 10 else torch.zeros(N, dtype=torch.bool, device=env.device)
prone = env.start_prone if hasattr(env, "start_prone") else torch.zeros(N, dtype=torch.bool, device=env.device)
eps = []
for e in range(N):
    eps.append({"env": e, "prone": bool(prone[e]), "success": bool(ok[e]), "stay_after_10s": bool(stay[e]), "t_up": float(t_up[e]),
                "final_z": round(float(Z[-1, e]), 3), "final_up": round(float(UP[-1, e]), 3),
                "final_legerr": round(float(legerr[e]), 3), "tau_peak_frac": round(float(tau_peak[e]), 3),
                "contact_peak_N": round(float(f_peak[e]), 1)})


def summ(sel):
    sel = [x for x in eps if sel(x)]
    if not sel:
        return None
    succ = [x for x in sel if x["success"]]
    return {"n": len(sel), "success": len(succ), "rate": round(len(succ) / len(sel), 3),
            "stay_after_10s": sum(x["stay_after_10s"] for x in sel),
            "t_up_median": float(np.nanmedian([x["t_up"] for x in sel])) if any(not math.isnan(x["t_up"]) for x in sel) else None,
            "final_z_median": float(np.median([x["final_z"] for x in sel])),
            "tau_peak_frac_median": float(np.median([x["tau_peak_frac"] for x in sel])),
            "contact_peak_N_median": float(np.median([x["contact_peak_N"] for x in sel])),
            "contact_peak_N_max": float(np.max([x["contact_peak_N"] for x in sel]))}


summary = {"policy": args.policy, "seconds": args.seconds, "noise": not args.no_noise, "seed": args.seed,
           "all": summ(lambda x: True), "supine": summ(lambda x: not x["prone"]), "prone": summ(lambda x: x["prone"])}
print("[eval] SUMMARY", json.dumps(summary))
json.dump({"summary": summary, "episodes": eps}, open(args.out + ".json", "w"), indent=1)
np.save(args.out + "_traj.npy", np.array(traj))  # (steps, 6, 36)
env.close()
app.close()
