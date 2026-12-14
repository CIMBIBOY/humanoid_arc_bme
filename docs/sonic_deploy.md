# Running GR00T SONIC on the G1 (Orin NX) with the `sonic` command

The whole-body walking policy (NVIDIA GR00T SONIC, TensorRT) runs on the robot's Jetson. A web client over Tailscale arms the robot and
sends walking commands. Four commands do everything; their settings live in one file, `config/sonic.yaml`.

```
sonic --deploy   start the SONIC deploy (the policy) in tmux
sonic --ui       start lidar + DLIO + the web client in tmux, print the address
sonic devoff     leave developer mode (the robot returns to the vendor's own control); same as `sonic --off`
sonic --stop     stop the web client and the lidar container
sonic --send     copy run logs to the engineering PC
sonic --status   what is running and which vendor mode the robot is in
```
Options: `--dry-run` (print what would happen), `--yes` (skip questions), `--config FILE` (another settings file).
`sonic` is a link to `deploy/sonic` in `~/.local/bin`; if it is missing: `ln -s ~/humanoid_arc_bme/deploy/sonic ~/.local/bin/sonic`.

## Before you touch anything (every time)
- The robot hangs on the rope/gantry, **taut**, feet clear. **5 m free** in front. The vendor remote is **in your hand**.
- You know where `O` is: in the deploy's tmux window, `O` is the hard stop.
- Check the battery on the remote (the runtime cannot read it). Motors should be cool (the runtime refuses to arm at 75 °C).
- Never run it with nobody at the robot. Nothing in this repo moves the robot without a person arming it in the web client.

## Start (about 3 minutes)
1. After every reboot: `sudo jetson_clocks`. (If you forget, the deploy asks for the sudo password itself.)
2. `sonic --deploy`, then `tmux attach -t deploy`. In window `sonic` (`Ctrl-b 0`) type the sudo password and `Y`. Wait for **Init Done**.
3. `sonic --ui` prints `open: http://100.x.x.x:8080/#token=...`. Open that address on a laptop on the same Tailscale network.
   Use **one** tab and keep it **in front** while the robot is armed (a hidden tab sends no heartbeat and the deadman disarms).
4. In the page all checks must be green (battery and "limits validated" stay *unknown*: that is expected). Slide/press **ARM**.
5. Hold **W** to walk. Release = the robot stands. **Space/Esc = STOP**. Keys: W/S forward/back, **Q/E turn**, A/D = diagonal with W
   (never sideways alone).

### Speed: what the sliders mean
The speed slider is a **fraction of the forward cap** in the limits file (`config/g1_limits_today.yaml`: 0.5 m/s). 80 % = 0.40 m/s.
The robot **does not step below 0.3 m/s** (slow-walk planner), so below ~60 % it just stands: the label turns red and the header's
"sending" field says "below 0.3: idle". The turn slider is a fraction of the turn cap (0.5 rad/s). The planner also logs what it sent.

## The `sonic` command
Settings come from `config/sonic.yaml`; this page and `deploy/sonic --help` list everything it takes.

| command | what it does | needs |
|---|---|---|
| `sonic --deploy` | start the SONIC deploy (the walking policy) in tmux `deploy:sonic`; wait for **Init Done** | |
| `sonic --ui` | lidar + DLIO + web page in tmux `deploy:runtime`, prints the address | |
| `sonic --ui --deploy-restarted` | the same, **once after restarting the deploy**: the next ARM takes a new heading reference. Cures "facing reference unknown" | a freshly started deploy |
| `sonic --stop` | stop the web page and lidar containers; the deploy is **not** touched (`O` in its window stops it: the robot goes limp) | |
| `sonic --status` | deploy, containers, tmux windows, vendor mode | |
| `sonic heading` | 30 s with the robot standing still: does the localiser's heading hold? OK / FAIL | `--ui` |
| `sonic stoptest` | watches while you drive: speed, stopping distance, braking rate. Sends nothing | `--ui` and the deploy; hold W for 3 s, release |
| `sonic devoff` (`sonic --off`) | leave developer mode: the vendor's own control takes the robot back. Asks if the robot is supported | deploy stopped |
| `sonic --send [RUN...]` | copy the latest (or named) run folders to `send.target` | |

Options: `--config FILE`, `--dry-run` (print only), `--yes` (no questions).

### Switches for one run (put them before `sonic --ui`)
| switch | default | effect |
|---|---|---|
| `G1_DEPTH=1` / `0` | from `ui.obstacle_guard` | depth guard / lidar guard |
| `G1_HEADING_FOLLOW=1` | off | walk where the body points (see below) |
| `G1_MAP_KEEP_S=<s>` | 60 | how long the map remembers a point |
| `G1_MESSAGE_CLOCK=1` | off | walking changes go out on a 1 s beat (not yet run on the robot) |
| `G1_MAP_PROCESS=0` | on | keep map, costmap and planner inside the runtime process (the old way) |
| `G1_LEVEL=0` | on | stop levelling the lidar by torso tilt |
| `G1_WALK_FLOOR=0` | on | let a goal slow below walking speed in turns (the robot then stands) |
| `G1_NO_MAP=1` | off | no map, no goals (saves CPU) |
| `G1_GOAL_SPEED`, `G1_STEER_DELAY`, `G1_MESSAGE_HOLD`, `G1_TURN_LEAD_S`, `G1_WALK_START` | unset | command timing experiments |

`SONIC_*` variables are set from `config/sonic.yaml` and overwrite anything exported in the shell.

## Open problems (2026-12-11, end of day)
- **Control loop stalls** (`control loop silent`, limit 0.15 s): it shares one Python process with the web page, map and planner. Fix: move
  map + costmap + planner to their own process. Until then: one browser tab, untick costmap / live scan when not needed.
- **Red map from stale points**: one point marks a cell until it expires. Fix: erase cells the lidar sees through, then keep the map longer.
- **Sideways drift**: not settled. Compare 4 m straight walks with and without `G1_HEADING_FOLLOW=1`.
- **Overheating in postures**: squat and kneel heated the waist to 75 C. Kneeling is removed; keep squats short.
- **Hands and the deploy's safety stop**: a joint over 35 rad/s makes the deploy exit and the robot goes limp (2026-12-11, getting up from
  face down). Check the right wrist and hand before the next run. Keep the rope able to catch the robot.
- **Squat floor 0.55 m is a guess**: set the height the operator trusts (`SQUAT_MIN_M` in `runtime/sonic_modes.py`).
- **Not yet tried on the robot**: depth guard walking, `sonic stoptest`, the route-leading-away refusal, the ARM stall fix beyond two ARMs,
  `facing_resync`.
- **Depth camera** sometimes delivers no frames (the depth guard then blocks walking): replug its USB cable.
- **Tests**: `test_nav_doorway.py::test_floored_move_holds_its_line_against_sideways_drift` fails (0.112 m, limit 0.1).

## Navigation log, costmap and map memory
Each run folder gets `nav.jsonl` (every plan with its reason, route and planning time; stops; position and the three headings twice a second)
and `nav_maps/goal_NNN.npz`. The costmap shows never-seen floor in grey. The map is kept 60 s (`G1_MAP_KEEP_S`); **Clear map** empties it.
(10 minutes was tried on 2026-12-11: stale points turned it red and slowed planning.)
Replanning reacts in about half the time it did.

Cells above the floor are erased once two scans in a row see through them (about 0.4 s), and count only once two scans have hit them.

## Walking sideways: heading follow (`G1_HEADING_FOLLOW=1`, off by default)
`G1_HEADING_FOLLOW=1 sonic --ui` makes the walking direction follow the measured body heading (at most 30 deg from the commanded one), so a
body that lags the command does not crab. The facing command is unchanged. Never run on the robot yet: first with the rope, W only.
`nav.jsonl` records `walk_correction_deg`.

## Lidar tilt correction
Every scan is levelled with the pelvis IMU and waist joints before the guard, 3D view and map see it (`G1_LEVEL=0 sonic --ui` turns it off).
The run log gets a `lidar_level` line each second: torso tilt, floor slope before and after, and the guard's nearest forward points.
**Not yet checked on real scans.** Check on the robot standing: in the 3D view a box ahead stays ahead and the floor stays unflagged.

## SONIC modes (page: Drive panel, Joystick tab)
All planner modes of the deploy are listed (walking, styled gaits, postures, floor gaits, boxing). **Only slow walk has been run on this robot.**
Any other mode: Joystick tab only, a typed `MODE <NAME>` confirmation, only while standing; arm, disarm and STOP go back to slow walk.
**Walk** (starts at 0.8 m/s) raises the forward limit to 1.0 m/s only while it is selected; it needs the obstacle guard, which stops it about 1.6 m short.
Run and the 0.7 m/s modes stay disabled by the 0.5 m/s limit. STOP in a posture makes the robot stand up. The lying, crawling and kneeling modes were removed and the squat stops at 0.55 m (2026-12-11: standing up from face down made the robot fall).

## What `config/sonic.yaml` switches
| key | meaning |
|---|---|
| `ui.obstacle_guard` | lidar corridor guard (slows/blocks forward motion at an obstacle, fail-closed if the lidar goes silent). **false** = nothing stops the robot at an obstacle except you. Needs `slam: true`. |
| `ui.slam` | start the Livox driver + DLIO in the `g1_slam` container. Off = no lidar, no obstacle guard, no map. |
| `ui.mapping` | live 3D lidar map in the page. Advisory; costs CPU (the 50 Hz loop dropped to 44-46 Hz and the page said "No control loop"). |
| `ui.limits` | speed caps file in `config/` (**not validated on hardware**). |
| `ui.bind` | `tailscale` (default), `lan` or `localhost`. The token is always required. |
| `ui.extra_args` | extra arguments for `runtime serve`. |
| `logging` | must stay `always`. Every run writes `~/g1_runs/run_*/{events,cmd,state}.jsonl` and `telemetry.mcap`; the tmux consoles are saved too. |
| `vendor.vendor_mode` / `vendor.confirm` | mode `sonic --off` selects (`ai`); ask "is the robot supported?" first. |
| `send.target` | `user@host:/path/` for `sonic --send` (scp; the PC asks for a password). |

**Not switchable on purpose** (they are the safety layer): the supervisor deadman (0.3 s without a heartbeat disarms), the speed limits,
the motor-temperature fault (75 °C), the tilt/state checks, the preflight, STOP, and `O`. A bad `sonic.yaml` is refused (e.g. guard on
without lidar, logging off).

## Stop
- `sonic --stop`: web client + lidar container.
- The deploy: **press `O` in the `sonic` tmux window with the robot supported** (it goes limp).
- `sonic --off`: only when the deploy is stopped and the robot is on the rope; the vendor controller then takes over its balance.
  Verify with `sonic --status` (`mode: 'ai'`; an empty mode means developer mode).

## Logs and how to send them
- Per run: `~/g1_runs/run_YYYYMMDD_HHMMSS/` (UTC folder names). `cmd.jsonl` has the commanded speeds, what the planner got
  (`planner.mode` 0 = idle, 1 = slow walk, `speed`), the obstacle state, and the yaw it integrated.
- `sonic --send [run_name ...]` copies the latest (or the named) run folders + the newest SONIC console to `send.target`.
  The runtime start logs (`go_*.log`) contain the web token and are **not** sent.

## Things that go wrong
| symptom | cause / fix |
|---|---|
| W does nothing, "sending" says "below 0.3: idle" | speed slider too low (< 60 %). |
| W does nothing, obstacle chip says blocked | something within the corridor (0.5 m wide, 0.4-3 m ahead): clear it. Do not switch the guard off to "make it work". |
| Armed, then disarmed after seconds | deadman: the page's tab was hidden/old tab with an old token open, or the loop was slow. One tab, in front. |
| "No control loop" | runtime loop < 45 Hz: turn `ui.mapping` off. |
| Lidar never comes up | wait ~1 min after power-on; check the cable (192.168.123.120). The runtime refuses to start without it when the guard is on. |
| `ReleaseMode`/mode confusion | `sonic --status` shows the vendor mode. |

## Files
`deploy/sonic` (the command), `deploy/go.sh` (lidar + runtime), `deploy/sonic_tools/` (config loader, vendor-mode tool),
`config/sonic.yaml`, `config/autonomy_lidar.yaml` (guard on) / `config/autonomy_noguard.yaml` (guard off),
`config/g1_limits_today.yaml`, `config/robot_runtime.yaml` (planner mode, dead band `min_walk_speed: 0.3`).
