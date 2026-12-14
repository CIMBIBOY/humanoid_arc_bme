# humanoid_arc_bme

Software for a Unitree G1 (29 DoF, Dex3 hands) with NVIDIA GR00T SONIC as the walking policy: the onboard stack that runs on the
robot's Jetson, the behaviour supervisor that gets the robot up and hands it to SONIC, the operator web UI, and an Isaac Sim stand-in
that runs the same code against a simulated robot.

| part | where | docs |
|---|---|---|
| Onboard stack: safety layer, operator runtime and command gateway, navigation (lidar + DLIO map, click-to-go), perception, skills (pick, door), SONIC planner adapter | `humanoid_arc_bme/onboard/`, `config/`, `deploy/` | [docs/onboard.md](docs/onboard.md), [docs/sonic_deploy.md](docs/sonic_deploy.md) |
| Behaviour chain: lying -> scripted get-up -> hand-over to SONIC -> walk -> fall guard / reflex -> settle -> get up again | `humanoid_arc_bme/behaviour/`, `standup/`, `deploy/sonic_patches/` | [docs/behaviour_chain.md](docs/behaviour_chain.md), [docs/behaviour_runbook.md](docs/behaviour_runbook.md), [standup/README.md](standup/README.md) |
| Operator UI: one page for the robot and the simulator (map, goals, behaviour state, STOP) | `humanoid_arc_bme/ui/` | [docs/sim_ui.md](docs/sim_ui.md) |
| Isaac Sim stand-in: G1 + sensors + SONIC deploy in generated scenes; the stack and the supervisor talk to it over DDS as to the robot | `humanoid_arc_bme/isaac/`, `scripts/isaac/`, `standup/sim/` | [docs/sim_ui.md](docs/sim_ui.md), [docs/behaviour_runbook.md](docs/behaviour_runbook.md) |
| CPU simulator (no GPU) for the onboard stack | `humanoid_arc_bme/cpusim/`, `scripts/demo_cpusim.py` | [docs/onboard.md](docs/onboard.md) |

Status: the SONIC deploy, the web client, lidar + DLIO and the scripted get-up with the v3/v4 hand-over have run on the robot
(`standup/robot_logs/`); the behaviour supervisor as a whole has run in Isaac only. Read the runbook before anything moves the robot.

## Run

Robot (Jetson): `deploy/sonic --deploy` / `--ui` (settings in `config/sonic.yaml`) and the behaviour supervisor
`python -m humanoid_arc_bme.behaviour check|run --iface <if>` (`config/behaviour.yaml`). Step by step: docs/sonic_deploy.md,
docs/behaviour_runbook.md.

CPU simulator: `python3 scripts/demo_cpusim.py --out demo.mp4`.

Isaac Sim 5.1 (an IsaacLab checkout provides it):

```bash
export ISAACLAB_DIR=/path/to/IsaacLab
./setup.sh                                                      # numpy<2 overlay (.deps/), G1 USD + AGILE into assets/, three.js
scripts/launch.sh scripts/isaac/g1_loco_gate.py --out loco.json # stand-in check (launch.sh: repo + overlay on PYTHONPATH)
standup/sim/run_instance.sh NAME 0 1 1                          # full behaviour chain; needs ARC_DATA_DIR, DEPLOY, LDP (runbook)
```

Machine-specific paths come from the environment, never from the repo: `ISAACLAB_DIR`, `ARC_ISAAC_PY`, `ARC_DATA_DIR`, `SCENE`,
`DEPLOY` / `LDP`, `HUMANOID_ARC_ASSETS`, `HUMANOID_ARC_WBC_DIR`, `GR00T_WBC_DIR`, `SONIC_SEND_TARGET`, `ROBOT_HOST`.

## Tests

```bash
python -m pytest -q                          # from the repo root: tests/, standup/runner/tests, standup/handover/tests, one session
python -m pytest -q --ignore=tests/export    # without onnxruntime / onnx (tests/export needs them)
node --check humanoid_arc_bme/ui/static/*.js # the UI scripts
```

Tests that need something absent (an upstream checkout, g++, a model file, the Jetson) skip.

## Layout

```
humanoid_arc_bme/  onboard/ (robot), behaviour/ (supervisor), ui/ (operator page), isaac/ (Isaac stand-in), cpusim/, navmap/, robots/ (asset paths)
standup/           the get-up engine (runner/, scripted/), hand-over protocol (handover/), Isaac chain harness (sim/), robot logs
deploy/            robot-side scripts: sonic, go.sh, slam/, ros2/, sonic_patches/ (the three SONIC deploy patches), robot_patches/
config/            YAML for the runtime, navigation, limits, SONIC and the supervisor
scripts/           launch.sh, Isaac gates and harnesses (isaac/), ONNX export (export/), CPU demo
tools/             Jetson helpers, vocabulary / detector export
docs/              design and operation docs; docs/report/ is the frozen semester report
```

## License

MIT, see [LICENSE](LICENSE). Third-party assets (NVIDIA's G1 USD and AGILE policy) are fetched by `setup.sh` under NVIDIA's terms and
are not redistributed here.
