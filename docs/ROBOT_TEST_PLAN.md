# Robot test plan (2026-12-02): ONE TRIP

The tests below are packaged so a single visit to the robot collects everything: `deploy/robot_patches/robot_selftest.py` runs steps 1-5 (and optionally 6) by itself over the same HTTP API as the web page and writes one report; `analyze_run.py` summarises the robot's own run folder afterwards.

```
# on the laptop (or on the robot), token as printed by `sonic --ui`:
python3 deploy/robot_patches/robot_selftest.py --url http://ROBOT:8080 --token TOKEN --phases A --out selftest_A_mapOFF      # read-only, ~2 min: loop rate, CPU, what the guard sees, pose/map
# restart the runtime with the MAP ON (mapping true in config/sonic.yaml / G1_NO_MAP unset), then again:
python3 deploy/robot_patches/robot_selftest.py --url http://ROBOT:8080 --token TOKEN --phases A --out selftest_A_mapON       # compare A1.loop_hz and see A4 (the map)
python3 deploy/robot_patches/robot_selftest.py --url http://ROBOT:8080 --token TOKEN --phases B --out selftest_B             # arms, STANDING, zero commands: deadman, STOP (asks ENTER)
python3 deploy/robot_patches/robot_selftest.py --url http://ROBOT:8080 --token TOKEN --phases C --speed 0.25 --walk-s 6 --out selftest_C   # only with gantry / safety line: a 1.5 m straight walk (asks ENTER twice)
python3 deploy/robot_patches/analyze_run.py ~/g1_runs/<the new run folder> --out run_report.txt
```
Send the `selftest_*` folders, `run_report.txt` and the robot's run folder (`sonic --send`). The script never arms in phase A, sends only ZERO commands in phase B, refuses speeds above 0.35 m/s or walks longer than 12 s in phase C, and sends STOP + disarm on any error or Ctrl-C. Watch the robot anyway; the physical stop is the real stop.
The pose was judged good by the operator on 2026-12-02; A4 records its jitter and the map state so it is measured too. The map is visible on the page when the map service is ON (3D map card); it was OFF on 2026-12-02 because it slowed the loop to 44-46 Hz: A1 with the map ON measures exactly that.

The manual steps follow; the script covers 1 (partly: the page itself must be looked at), 2, 3, 4, 5.

For the operator. Each step has a PASS rule. Stop at the first step that fails, keep the logs (`sonic --send` or the run folder) and tell the dev session. Always: robot on the gantry or a safety line, one person at the physical stop, a second at the keyboard, nobody in front of the robot unless the step says so. Limits: `g1_limits_today.yaml` (vx max 0.5): for steps 6-8 use the UI speed at 0.2 m/s first.

Before step 1: the patch `deploy/robot_patches/robot_patch_deadman_and_lidar3d.patch` is applied on the robot (`git apply --check`, then `git apply`), the tests pass (`python3 -m pytest tests/onboard/test_operator.py tests/onboard/test_lidar_distance_view.py -q`), `config/robot_runtime.yaml` has `deadman_action: inhibit`, `inhibit_max_s: 8.0`, `min_loop_hz: 40.0`.

## 1. The page (robot standing, NOT armed)
Open the UI. PASS: it loads, status updates, the map card has the new checkbox "live scan + guard" and a text line under the map. Tick it: the scan appears as small points (no big blocks), a green box (the guard's zone) in front and a dashed one behind, the robot at the centre. If nothing is drawn, press F12 and send the console error. The checkbox must switch everything off.

## 2. What the guard sees (the 0.4 m phantom). Standing alone, nobody in front
`python3 deploy/robot_patches/capture_guard.py --url http://ROBOT:8080 --token TOKEN --n 40 --out phantom_a.json` (read-only). Repeat with the arms hanging normally (a), then with someone standing 2 m away (b).
PASS: forward reading is "clear" (no number) with nobody in front. If a number like 0.41 m shows: look at the red/white points on the page and at `used(x,y,z)` in the printout: x about 0.4 and z about 0.5-0.9 with y beside the body means the robot's own forearms/hands (fix: raise min_range or narrow the zone); one fixed point straight ahead means a mount/extrinsic error (fix the lidar mount values in config/autonomy_lidar.yaml). Send `phantom_a.json`.

## 3. Control loop rate and CPU (standing, armed state not needed)
Read `loop_hz` in the UI for 60 s with the map service OFF, then ON (G1_NO_MAP=1 off). PASS: >= 45 Hz with the map off; write down the number with the map on. Also `top -H` for 30 s: which python thread uses the CPU. Send both numbers. (2026-12-02: 47-49 Hz with the map off, 44-46 on, python about 112% CPU: the loop is not at 50 Hz and that is a finding on its own.)

## 4. Deadman (standing, armed, one key held but NOT walking: speed slider at minimum)
a) Hold a key, then block the heartbeat for about 0.5 s (browser devtools "offline" for a moment). PASS: the page says NO HEARTBEAT, the robot stays armed and standing, no disarm in the event list.
b) After the heartbeat returns, keep the key held: the robot must NOT move. Release every key, press again: now it may move.
c) Block the heartbeat for 10 s. PASS: after about 8 s the robot disarms with `deadman_timeout` and keeps standing.
d) STOP in the UI and the remote's stop still work in every state above.

## 5. Safety stops, standing
UI STOP, the physical stop, the remote: each must give a confirmed stop. Disarm then re-arm works. PASS: all three, with the stop confirmed within 0.3 s.

## 6. Teleop walk (gantry / safety line), straight 3 m at 0.2 then 0.3 m/s
PASS: no disarm, no stumble, tilt p99 <= 8 deg (the baseline of 2026-12-02: 8.1 deg), no `deadman_timeout` in the event list. Send the run folder.

## 7. The pose (DLIO) and the map
Walk 3 m forward and 3 m back by teleop. PASS: the map pose returns within 0.3 m of the start and `sigma` stays small; the loop rate stays >= 40 Hz with the map ON. If not: no navigation until fixed.

## 8. Navigation (the robot's simple waypoints), empty straight route, guard ON
Only after 2, 4, 6, 7 pass. Send one 3 m goal, arm, hold HOLD TO RUN. PASS: it walks the route, stops at the goal, a hand placed in front stops it, and the 3D view shows the hit that stopped it.
The planner that goes around obstacles (click-to-go) is NOT on the robot yet: it is only validated in the simulator and has a separate port stage.
