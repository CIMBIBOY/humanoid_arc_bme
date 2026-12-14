# FINAL SWAP (get-up runner -> SONIC), Isaac only, 2026-12-14. Ship: hand-over patch v4 on plan i2, ramp 0.5. i2h NOT shipped.
VERDICT: READY for the supervised first robot trial of v4 (opt-in, fail-closed, 0 falls in 5 cycles). NOT met: pitch p2p target 4.6 deg (5.6 measured).
## Cause found (task 1): the old comparison was contaminated by a HARNESS BUG
swap_loop.py sent `idle_msg(None)` = facing = robot WORLD yaw into the deploy's own frame from 1.6 s after the start: constant yaw spin 3-5 rad/s (1100-1800 deg in 8 s) in
nearly every cycle of EVERY plan, baseline and v4 alike. Its onset (hip-yaw swing, R hip yaw q8 to -1.5 rad) at +1.9-2.3 s is the k1 leg dq 12.5 rad/s spike: after the 1.34 s
hold/shadow/fade had ended, so NOT the patch. Fixed (default `--idle-facing frame0`; old = `chase`). The 7.8/6.5 deg and 1.68/0.56 numbers from fb_base/fb_v4 include that spin.
Remaining p2p (spin-free): SONIC leaves i2's default stance (knee 0.67, hip -0.35, ankle -0.36, arms 0.2/0.6) for its OWN idle stance (knee 0.17-0.19, hip +0.05, ankle -0.17..-0.19,
elbows 1.1, shoulder yaw -+0.65) within 0.5-1.5 s after the policy goes live; pelvis pitch dips 2.1 -> -1.6..-5.0 deg then settles at +0.8. Stance: swap/stance_sonic_idle.json.
## Results (house floor, i2, ramp 0.5, colliders, seed 2, harness fixed, first 3 s after the gate)
| | falls | pitch p2p mean (range) | pitch-gyro peak mean (max) | roll-gyro mean (max) | leg dq peak max |
|---|---|---|---|---|---|
| v4 current, 5 cycles (swap_runs/ff_v4) | 0/5 | 5.60 (3.76-7.15) | 0.54 (1.05) | 0.44 (1.16) | 5.2 rad/s |
| baseline v3 path, 5 cycles (swap_runs/ff_base) | 0/5 | 7.56 (5.39-12.89) | 1.89 (3.05) | 1.19 (1.63) | 7.6 rad/s |
| i2h (plan end = SONIC stance), 3-cycle try (h1_v4, h2_v4) | get-up never reached DONE (tilt 3.4 > 3 deg gate; e_ref only estimated, no MuJoCo) / 2nd try p2p 8.8, first attempt failed | worse | | | |
i2h is therefore dropped (files kept: build_i2h.py, traj/getup_back_i2h.npz, runner/layout_scripted_g1_back_i2h.yaml, check passes; do not use). Fade/shadow env knobs untried.
## Invariants (from logs, ff_v4 x5)
One writer: runner's last send is 1-2 ticks after GATE_OPEN, RELEASED 20-40 ms after the gate (limit 80 ms), no runner fault, same pattern as the v3 baseline.
Fail-closed: runner command stopped 15 s into the get-up (stale_v4): deploy `ERROR: handover hold: the runner's last rt/lowcmd is 5186 ms old (limit 150) -> exiting (3), NO command was sent`; runner back in HOLD_FOR_SONIC.
Torque residual at the switch 15-19 Nm (limits 50/25/8), never CLAMPED.
## Robot steps (Jetson, ~/GR00T-WholeBodyControl/gear_sonic_deploy; nothing here was run on the robot)
1. `grep -n "standing-start patch v3" src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp` must hit (sim pre-v4 copy has 3 hits). If not: STOP.
2. Copy `night/fable/apply_handover_patch.py` there. `python3 apply_handover_patch.py <cpp> --check` must print "all anchors found once; not written". Do NOT use `patch`: the .patch has sim-only stop-gate context.
3. `cp <cpp> <cpp>.pre_handover_v4; cp target/release/g1_deploy_onnx_ref target/release/g1_deploy_onnx_ref.bin_prehandover; python3 apply_handover_patch.py <cpp>` (6 edits).
   Dry run on the sim pre-v4 source reproduces the sim copy byte-identically. Rebuild exactly as v3 was built there (sim: `cd $SE/build109 && source $SE/env.sh && CPATH=$SE/sysroot/usr/include
   CPLUS_INCLUDE_PATH=$SE/sysroot/usr/include make g1_deploy_onnx_ref`, 40 s). Undo = copy the .bin_prehandover back.
4. Start order: (a) get-up runner first (plan i2 layout, publishes rt/lowcmd) (b) `SONIC_START_GATE_FILE=/tmp/sonic_gate SONIC_STANDING_START_RAMP_S=0.5 SONIC_HANDOVER_HOLD=1 bash deploy.sh --input-type zmq_manager --zmq-host 127.0.0.1 real`
   Optional knobs (defaults 0.3 / 1.0): SONIC_HANDOVER_SHADOW_S (0.1-1), SONIC_HANDOVER_FADE_S (0-5). Needs GATE_FILE and the RAMP variable (else exit 2). Unset SONIC_HANDOVER_HOLD = the v3 path.
5. Expect in the deploy log: "[handover] v4 on", "holding the runner's last command", "policy output live after 15 shadow ticks ... largest residual X Nm" (no CLAMPED), "done". Any "exiting (3)" = nothing was sent, runner keeps the robot.
Open on the robot (cannot be tested in sim): motors must honour LowCmd tau feed-forward; DDS rt/lowcmd read by the deploy needs the same domain/interface; keep the safety kit attached; expect p2p ~5 deg, not 4.6.
