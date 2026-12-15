# standup: the G1 get-up engine

The scripted get-up and the hand-over to SONIC that the behaviour supervisor (`humanoid_arc_bme/behaviour`, design
`docs/behaviour_chain.md`, operation `docs/behaviour_runbook.md`) drives. The modules use flat imports;
`humanoid_arc_bme/behaviour/standup_core.py` is the one place that puts `runner/` and `scripted/` on the path.

| folder | what |
|---|---|
| `runner/` | `getup_runner.py`: the safety state machine over rt/lowstate -> rt/lowcmd (prechecks, watchdog, clamps, e-stop rules, the finished check, the SONIC start gate, the post-release watch). `getup_scripted.py`: the scripted controller on top of it (`ScriptedRunner`, `load_checked`). `gate_spec.py`: the one definition of "get-up finished". `sonic_start.py`: the ZMQ start sender and deploy process checks. `reposition.py`: the optional limb reposition before a plan (off by default). |
| `runner/layout_scripted_g1_*.yaml` | one layout per shipped plan; each pins its plan by sha256 (`scripted.traj_sha256`). |
| `scripted/` | `player_core.py` (keyframe player), `balance.py` (standing balancer, leg kinematics), `fall_guard.py` (fall detector and reflex) with its tuned spec `fall_guard_spec_v3.json`, and the shipped plans `traj/getup_back_i2w.npz`, `traj/getup_front_f3w.npz` (robot-proven, `robot_logs/2026-12-15/`). |
| `handover/` | `PROTOCOL.md`: the hand-over protocol (gate, finished check, aborts); `tests/`: the deploy patch's config validation compiled with g++. The patches themselves are in `deploy/sonic_patches/`. |
| `sim/` | the Isaac full-chain harness: `run_instance.sh` -> `py.sh` -> `sup_chain.py` (physics + world; the supervisor runs as on the robot), its Isaac parts (supervisor launch, lying spawn, world, the arm/thigh colliders `g1.usd` lacks) live in `humanoid_arc_bme/isaac/supervised.py` and `colliders.py`, shared with `scripts/isaac/sim_ui.py --behaviour` / `scripts/isaac/e2e.sh` (the same chain behind the operator web page). |
| `robot_logs/` | real-robot runs (runner logs, SONIC logs, a README per session). Evidence: paths inside name the tree of that day. |

Tests: `runner/tests` (fixtures in `runner/tests/fixtures/`: test data only, no shipped layout or default points there) and
`handover/tests`; both run with the rest from the repo root (`python -m pytest`, see the top-level README).
