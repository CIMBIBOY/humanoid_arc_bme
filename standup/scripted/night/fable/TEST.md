# fable hand-off: what to test (written 2026-12-14, NOTHING here was run in Isaac by the author)

## 1. Swap: deploy hand-over patch v4 (hold + shadow + torque fade)
Files: `apply_handover_patch.py` (anchor-based applier, design in its docstring), `sonic_handover_v4.patch` (same change as a diff against the sim copy),
`runner/layout_scripted_g1_back_i2r.yaml` (i2 plan, same sha, plus `require_ready: true` = gate only after gyro rms < 0.1 rad/s and tilt < 2 deg for 1 s).
State: applied to the SIM copy and built (compiles and links, 14:42). Not run once. Backups: `sonic_env/g1_deploy_onnx_ref.cpp.pre_handover_v4`,
`sonic_env/g1_deploy_onnx_ref.bin_prehandover` (copy it back over `gear_sonic_deploy/target/release/g1_deploy_onnx_ref` to undo).
With SONIC_HANDOVER_HOLD unset the command path is the old v3 one.
Rebuild (sim copy):
    SE=/media/satiadmin/data0/humanoid_arc_data/sonic_env; cd $SE/build109 && source $SE/env.sh && \
    CPATH=$SE/sysroot/usr/include CPLUS_INCLUDE_PATH=$SE/sysroot/usr/include make g1_deploy_onnx_ref      # 40 s
Run, 3 seeds each (1 cycle = 1 randomised condition; pick an IDX nobody uses; about 1.5 min per cycle + 40 s warm-up):
    cd /home/satiadmin/isaacsim/wt_night_front/standup/scripted/night/swap
    ./run_swap.sh fb_base 7 2 3 --warmup-s 40 --extra-colliders --back-plan i2 --ramp 0.5                                   # baseline, paired seeds
    SONIC_HANDOVER_HOLD=1 ./run_swap.sh fb_v4 7 2 3 --warmup-s 40 --extra-colliders --back-plan i2 --ramp 0.5               # patch only
    SONIC_HANDOVER_HOLD=1 ./run_swap.sh fb_v4r 7 2 3 --warmup-s 40 --extra-colliders --back-plan i2r --ramp 0.5             # patch + stillness gate
    python3 summarize_swap.py /media/satiadmin/data0/humanoid_arc_data/swap_runs/{fb_base,fb_v4,fb_v4r}
Knobs if v4 is not enough: SONIC_HANDOVER_FADE_S (default 1.0; 0 = no torque fade, 0..5), SONIC_HANDOVER_SHADOW_S (default 0.3; 0.1..1).
First check that the patch was active: `grep '\[handover\]' .../fb_v4/result.k0.deploy.log` must show "v4 on", "holding the runner's last command",
"policy output live ... largest residual X Nm", "done". No such lines = the env did not reach the deploy (then the run is a plain baseline).
Pass: swap_ok 3/3 (0 falls) AND pitch_p2p mean <= 4.6 deg AND gy_pitch_peak mean <= 1.0 rad/s (baseline 9.3 deg / 2.05 rad/s; noise +-0.5 rad/s), roll gyro peak not above baseline (1.28).
Known ways it can fail (look for these first):
- deploy log "refused: handover hold: ... bad CRC" or "... ms old" or "no rt/lowcmd ... seen": the capture of the runner's last command failed; the deploy exits 3 without a command and the runner takes back over (fail-closed, but no swap).
- the warm-up deploy exits 2 "SONIC_HANDOVER_HOLD needs ...": the harness starts it without the ramp variable; then unset the variable for the warm-up.
- the runner never reaches RELEASED and takes back over 80 ms after the gate: it did not see our first command as foreign (CRC marker did not work).
- a fall 0.3-1.5 s after the gate: the frozen hold (0.04 s INIT + start delay + 0.3 s shadow, no balancer) or the fade is too long; try SHADOW 0.1, FADE 0.5.
- "largest residual ... CLAMPED" (limits 50 / 25 / 8 Nm legs / waist / arms): torque continuity was not kept; report the value.
Robot copy (NOT done, NOT verified against the robot's file; the workstation's GR00T source has no v3 patch, so I could not dry-run it):
    cd ~/GR00T-WholeBodyControl/gear_sonic_deploy
    python3 apply_handover_patch.py src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp --check     # must print "all anchors found once"
    cp src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp{,.pre_handover_v4} && python3 apply_handover_patch.py src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp
    then rebuild exactly as the v3 patch was built there (I do not know that command), keep the old binary, and run with
    SONIC_START_GATE_FILE=/tmp/sonic_gate SONIC_STANDING_START_RAMP_S=0.5 SONIC_HANDOVER_HOLD=1
Not for the robot before the Isaac pass above. Open robot questions: the real motors must honour LowCmd tau (feed-forward) as Isaac does; the runner's post-release alarms were not re-read for v4.

## 2. Face-down: getup_front_f1  (DO NOT RUN ON THE ROBOT)
Files: `build_front_f1.py` -> `scripted/traj/getup_front_f1.npz` (sha256 1caec0f3...0900, 46.4 s), `runner/layout_scripted_g1_front_f1.yaml`. `getup_scripted.py check` passes (format and pin only).
It is a paper design: Design A keyframed roll (28 s), no FK, no clearance check, no Isaac run. The sit-up/tuck rows are still i2's (hands push with up to ~1000 N in Isaac), so limits (a) and (f) are expected to FAIL there.
    cd /home/satiadmin/isaacsim/wt_night_front/standup/scripted/night/isaac_getup
    for S in 1 2 3; do ./run.sh f1_plane_s$S getup_front_f1 layout_scripted_g1_front_f1.yaml front $S --ground plane --extra-colliders 1; done
    for S in 1 2 3; do ./run.sh f1_house_s$S getup_front_f1 layout_scripted_g1_front_f1.yaml front $S --ground scene --extra-colliders 1; done
Output: /media/satiadmin/data0/humanoid_arc_data/ig_runs/NAME/result.json (+ sN_ticks.npz). Thresholds per trial, every phase:
| limit | key | pass |
| (a) hand floor force | lim[phase].F_floor [L,R] | <= 140 N |
| (a) wrist torque | tau_meas/eff of the wrist joints in sN_ticks.npz (tau_ratio_peak gives only the worst joint) | <= 0.8 |
| (b) hand-body force | lim[phase].F_hand_trunk, F_self (cross-check hd3_min / hh_min: PhysX robot-robot pairs unverified) | <= 20 N |
| (c) hand under body | coll[phase].hclr_min, clr_viol_s (geometric proxy) | hclr_min >= 0, clr_viol_s = 0 |
| (d) hand speed vs torso | lim[phase].hand_speed_rel_torso | <= 2 m/s |
| (e) contact onset speed | onset_speed_max, onsets | <= 1 m/s |
| (f) support path | lim[phase].F_floor_dex | = 0 (support only in F_floor_wrist) |
| joints | lim[phase].dq_ratio_peak, tau_ratio_peak | <= 0.7, <= 0.8 |
| stands | result == "STOOD" | 6/6 for this short test (brief: >= 11/12) |
First question to answer with seed 1 on the plane: does the roll turn the body at all (pelvis roll through 180 deg), and are the joint signs right.
