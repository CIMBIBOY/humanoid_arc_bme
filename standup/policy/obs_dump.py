"""Isaac closed-loop rollout that records env 0's exact policy observation, action and full root/joint state,
so mj_sim.py's observation builder can be compared term by term (obs_compare.py).

    python.sh obs_dump.py --policy logs/r5_last.pt --seconds 6 --out logs/obsdump_r5.npz
"""
import argparse
import builtins
import functools
import sys
from pathlib import Path

builtins.print = functools.partial(builtins.print, flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--seconds", type=float, default=6.0)
ap.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from standup import robot_params as P  # noqa: E402
from standup.env_cfg import G1StandupEnvCfg  # noqa: E402

cfg = G1StandupEnvCfg()
cfg.scene.num_envs = 4
cfg.seed = 7
cfg.actions.joints.assist_init = 0.0
cfg.episode_length_s = args.seconds + 5.0
cfg.curriculum.assist = None
cfg.observations.policy.enable_corruption = False
env = ManagerBasedRLEnv(cfg=cfg)
env.assist_scale = 0.0
policy = torch.jit.load(args.policy, map_location=env.device).eval()
r = env.scene["robot"]
jids = env._standup_jids
rec = {k: [] for k in ("obs", "act", "pos", "quat_xyzw", "lin_vel_w", "ang_vel_w", "ang_vel_b", "grav_b", "q", "qd", "tgt")}
obs, _ = env.reset()
with torch.inference_mode():
    for i in range(int(args.seconds / P.CONTROL_DT)):
        # state and obs BEFORE the action (obs was computed from this state)
        rec["obs"].append(obs["policy"][0].cpu().numpy())
        rec["pos"].append((r.data.root_pos_w.torch[0] - env.scene.env_origins[0]).cpu().numpy())
        rec["quat_xyzw"].append(r.data.root_quat_w.torch[0].cpu().numpy())
        rec["lin_vel_w"].append(r.data.root_lin_vel_w.torch[0].cpu().numpy())
        rec["ang_vel_w"].append(r.data.root_ang_vel_w.torch[0].cpu().numpy())
        rec["ang_vel_b"].append(r.data.root_ang_vel_b.torch[0].cpu().numpy())
        rec["grav_b"].append(r.data.projected_gravity_b.torch[0].cpu().numpy())
        rec["q"].append(r.data.joint_pos.torch[0, jids].cpu().numpy())
        rec["qd"].append(r.data.joint_vel.torch[0, jids].cpu().numpy())
        a = policy(obs["policy"])
        rec["act"].append(a[0].cpu().numpy())
        obs, _, term, trunc, _ = env.step(a)
        rec["tgt"].append(r.data.joint_pos_target.torch[0, jids].cpu().numpy())
        if bool(term[0] | trunc[0]):
            print("[dump] env0 reset at step", i)
            break
np.savez(args.out, **{k: np.array(v) for k, v in rec.items()}, body_names=np.array(r.body_names))
print("[dump] saved", args.out, len(rec["obs"]), "steps; root body =", r.body_names[0])
env.close()
app.close()
