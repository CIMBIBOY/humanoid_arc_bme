"""Smoke test of the get-up env: build it, hold the lying pose (or stand at the default pose), print states, time it.

    python.sh smoke.py --headless --num_envs 16 --mode lie|stand|bench
"""
import argparse
import builtins
import functools
import sys
import time
from pathlib import Path

builtins.print = functools.partial(builtins.print, flush=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=16)
ap.add_argument("--mode", default="lie")
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
import isaaclab.envs.mdp as base_mdp  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402

from standup import robot_params as P  # noqa: E402
from standup import mdp  # noqa: E402
from standup.env_cfg import G1StandupEnvCfg  # noqa: E402

cfg = G1StandupEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.actions.joints.assist_init = 0.0
if args.mode == "stand":
    cfg.events.reset_lying = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")
env = ManagerBasedRLEnv(cfg=cfg)
r = env.scene["robot"]
print("joint names (articulation order):", r.joint_names)
print("body names:", r.body_names)
print("standup jids:", env._standup_jids)
print("masses:", [round(float(m), 3) for m in r.data.body_mass.torch[0]])
print("effort limits (hw order):", r.data.joint_effort_limits.torch[0, env._standup_jids].tolist() if hasattr(r.data, "joint_effort_limits") else "n/a")
print("stiffness (hw order):", r.data.joint_stiffness.torch[0, env._standup_jids].tolist())
obs, _ = env.reset()
print("obs shapes:", {k: tuple(v.shape) for k, v in obs.items()})
if args.mode == "stand":
    a = torch.zeros(env.num_envs, 29, device=env.device)
else:
    a = ((torch.tensor(P.LYING_ANGLES) - torch.tensor(P.DEFAULT_ANGLES)) / P.ACTION_SCALE).to(env.device).repeat(env.num_envs, 1)
if args.mode == "bench":
    a = torch.zeros(env.num_envs, 29, device=env.device)
steps = int(args.seconds / P.CONTROL_DT)
log = []
t0 = time.time()
for i in range(steps):
    if args.mode == "bench":
        a = torch.randn(env.num_envs, 29, device=env.device) * 0.8
    obs, rew, term, trunc, info = env.step(a)
    if i % 10 == 0 or i == steps - 1:
        print(f"t={i*P.CONTROL_DT:5.2f} pelvis_z={mdp.pelvis_z(env)[:4].tolist()} torso_up={mdp.torso_up(env)[:4].tolist()} "
              f"grav0={r.data.projected_gravity_b.torch[0].tolist()} rew={rew[:2].tolist()}")
    log.append(np.concatenate([r.data.root_pos_w.torch[0].cpu().numpy() - env.scene.env_origins[0].cpu().numpy(),
                               r.data.root_quat_w.torch[0].cpu().numpy(),
                               r.data.joint_pos.torch[0, env._standup_jids].cpu().numpy()]))
torch.cuda.synchronize()
dt = time.time() - t0
print(f"{steps} steps x {env.num_envs} envs in {dt:.1f}s = {steps*env.num_envs/dt:.0f} env-steps/s; "
      f"gpu mem {torch.cuda.max_memory_allocated()/1e9:.2f} GB (torch)")
print("final pelvis z: mean", float(mdp.pelvis_z(env).mean()), "min", float(mdp.pelvis_z(env).min()), "max", float(mdp.pelvis_z(env).max()))
if args.out:
    np.save(args.out, np.array(log))
    print("saved", args.out)
env.close()
app.close()
