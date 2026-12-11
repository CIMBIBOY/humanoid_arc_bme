"""Train the G1 get-up policy (PPO, rsl_rl) in Isaac Lab.

    ./run_kit.sh NAME train.py --num_envs 4096 --iters 3000 --run NAME [--resume ckpt.pt] [--assist 0.6] [--prone 0.0]

Every --chunk iterations: checkpoint, TorchScript + ONNX export and curriculum state into logs/rsl_rl/NAME/.
"""
import argparse
import builtins
import functools
import json
import os
import sys
import time
from pathlib import Path

builtins.print = functools.partial(builtins.print, flush=True)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--iters", type=int, default=3000)
ap.add_argument("--chunk", type=int, default=100)
ap.add_argument("--run", required=True)
ap.add_argument("--resume", default=None)
ap.add_argument("--assist", type=float, default=0.6)
ap.add_argument("--prone", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--init_std", type=float, default=None)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
import importlib.metadata as md  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from standup.agent_cfg import StandupPPOCfg  # noqa: E402
from standup.env_cfg import G1StandupEnvCfg  # noqa: E402

env_cfg = G1StandupEnvCfg()
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env_cfg.actions.joints.assist_init = args.assist
env_cfg.events.reset_lying.params["prone_prob"] = args.prone
agent = StandupPPOCfg()
agent.seed = args.seed
if args.lr:
    agent.algorithm.learning_rate = args.lr
if args.init_std:
    agent.actor.distribution_cfg.init_std = args.init_std
agent = handle_deprecated_rsl_rl_cfg(agent, md.version("rsl-rl-lib"))

log_dir = HERE / "logs" / "rsl_rl" / args.run
log_dir.mkdir(parents=True, exist_ok=True)
env = ManagerBasedRLEnv(cfg=env_cfg)
env.unwrapped.assist_scale = args.assist
venv = RslRlVecEnvWrapper(env)
runner = OnPolicyRunner(venv, agent.to_dict(), log_dir=str(log_dir), device=agent.device)
if args.resume:
    runner.load(args.resume, load_cfg={"actor": True, "critic": True, "optimizer": True, "iteration": False})
    print("[train] resumed from", args.resume)
    if args.init_std is not None:  # reset the exploration noise of a resumed policy
        pol = runner.alg.get_policy()
        for n, p in pol.named_parameters():
            if "std" in n:
                with torch.no_grad():
                    p.fill_(args.init_std)
                print("[train] reset", n, "to", args.init_std)

json.dump(vars(args), open(log_dir / "args.json", "w"), indent=1)
done = 0
t0 = time.time()
while done < args.iters:
    n = min(args.chunk, args.iters - done)
    runner.learn(num_learning_iterations=n, init_at_random_ep_len=(done == 0))
    done += n
    it = runner.current_learning_iteration
    runner.save(str(log_dir / f"model_{it}.pt"))
    try:
        runner.export_policy_to_jit(str(log_dir), "policy.pt")
        runner.export_policy_to_onnx(str(log_dir), "policy.onnx")
    except Exception as e:  # noqa: BLE001
        print("[train] export failed:", repr(e))
    u = env.unwrapped
    state = {"iter": it, "assist": float(u.assist_scale), "succ_ema": float(getattr(u, "_succ_ema", -1)),
             "elapsed_min": round((time.time() - t0) / 60, 1)}
    json.dump(state, open(log_dir / "curriculum.json", "w"))
    print("[train] chunk done", state)
    if (log_dir / "STOP").exists():
        print("[train] STOP file found, finishing")
        break
env.close()
app.close()
