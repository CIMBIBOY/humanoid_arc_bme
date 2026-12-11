# Isaac campaign spec for the lead (prepared 2026-12-11, NOT run; nothing here was executed on Isaac)

Goal: put a number with a confidence bound on the switch itself, and a smaller end-to-end number on the whole chain, with the real
deploy binary (patch v3) and, for the chain, the robot-side runner code. All paths are the Ramszesz paths the scripts already use.

Bounds used below are two-sided Clopper-Pearson 95 % upper limits on the failure rate (scipy `beta.ppf(0.975, k+1, n-k)`):

| failures k | N=50 | N=300 |
|---|---|---|
| 0 | 7.1 % | 1.2 % |
| 1 | 10.7 % | 1.8 % |
| 2 | 13.7 % | 2.4 % |
| 3 | 16.6 % | 2.9 % |

So N=50 can never certify the switch (0/50 still allows 7 %). It is a regression check of the wiring. The switch claim comes from the N=300.

## Campaign S: the switch alone, N = 300

What it measures: from a STANDING robot (root pinned until the deploy's first command, then free), the gate-time state, the touch, the
patched deploy's ramp, the ZMQ start and SONIC's CONTROL, 10 s of idle. No get-up involved, so get-up failures cannot dilute it.

Harness (existing): `scripted/handover_rand.py` = `handover/handover_sim.py` + per-trial randomisation (scene friction 0.4-1.2, torso mass
-1..+3 kg, get-up PD gains x0.8-1.2, private SONIC debug port, per-trial real-time factor `rt_trial`). Its own gate is
`handover_common.FinishedCheck` (the same thresholds as the runner, SWITCH_REVIEW b1). The stand-in is `handover/getup_teleport.py:make`.

Two variants, 150 trials each (total 300):

* **S-ideal**: `getup_teleport.py:make` (existing): exact SONIC default stance, no velocity, no error. Isolates friction, mass, gain
  randomisation and the ramp.
* **S-gate**: `handover/getup_teleport_rand.py:make` (NEW, UNTESTED, 45 lines, written without Isaac): knee +0..0.12 rad (hip and ankle pitch half
  of it), lean 0..2.8 deg, arms +-0.10, waist yaw +-0.05, all inside the gate. Joint velocity is not randomised (API limit). If it fails to
  run, fall back to `handover/free_start_sim.py --variant knee|lean --scale 1,2,3 --ramp 0.5 --pin first_cmd` (existing; ungated standing
  start, no gate file) for N>=20 each as the perturbation evidence and report S-ideal alone.

Command (per chunk of 50 trials, six chunks per variant, ONE Kit process at a time, guard budget 3 cores / 15 GB as in `run_isaac_rand.sh`):

```bash
S=/var/lib/sim-cache/work/standup_overnight/scripted; H=/var/lib/sim-cache/work/standup_overnight/handover
cd /var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme; source ../../kit_env.sh; W=/var/lib/sim-cache/work
DEPLOY=$W/standup_overnight/deploy_copy/gear_sonic_deploy; LDP=$W/TensorRT/lib:$W/cuda-12.9/lib64:$W/onnxruntime/lib
export HUMANOID_ARC_DDS_LIB=$W/cyclonedds_010x/lib/libddsc.so.0
for CH in 1 2 3; do           # S-ideal; for S-gate use --getup $H/getup_teleport_rand.py:make and NAME sw_gate_$CH
  python3 ../tools/guard/guarded_run.py run --name sw_ideal_$CH --cores 3 --mem 15 --timeout 6000 --wait 600 --kit -- \
    env RAND_SEED=$((4000+CH)) SWITCH_SEED=$((9000+50*CH)) OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
    $ARC_ISAAC_PY $S/handover_rand.py --scene $ARC_DATA_DIR/scratch_scenes/wg0.2.0-house3-001208 --deploy-dir $DEPLOY --deploy-ld $LDP \
    --n 50 --pose back --getup $H/getup_teleport.py:make --stand 10 --effort-limits --out $S/isaac/sw_ideal_$CH.json \
    > $S/isaac/sw_ideal_$CH.guard.txt 2>&1
done
```

(`--n 50` x 3 chunks x 2 variants = 300. Seeds 4001+ are new; earlier campaigns' seeds are not in this import. Replay a failing trial with
`RAND_PAIRS=seed:k`.) Wall time: each trial restarts the deploy (about 25 s model load + 10 s stand + overhead), so about 50 min per chunk of
50 at real time, plus a 150 s warm-up per process. Do not run two Kit jobs at once (real-time factor).

Validity (from OPUS_REVIEW section 1: trials at 0.15-0.2x real time failed for sim reasons): a trial counts only if `rt_trial` >= 0.9 and
`handover/summ.py` marks it valid. Invalid trials are re-run with the same `RAND_PAIRS`, not dropped silently; report how many.

Pass criteria for S (all of them):

1. Harness PASS in every valid trial: no fall (truth pelvis z >= 0.6 m and tilt <= 20 deg from the gate to the end of the stand) and final
   tilt <= 10 deg (`handover_sim.py` docstring, step 5).
2. Per trial, from the JSON: `deploy_exit` is null/0 (not 2 or 3), `deploy_standing_start` true, `gate_status` ends in `open`,
   `status_before_gate` ends in `pose-ok`.
3. From the deploy log of each trial: `[standing-start] pose captured` then `Init Done` then `transitioning to CONTROL state`, the last
   within 0.60 s of the first command (ramp 0.5 s + one tick); report the distribution.
4. Max tilt in the 3 s after the gate: report median / p95 / max. ROBOT_TEST_PLAN S4 go limit: < 10 deg and pelvis drop < 5 cm. MuJoCo
   (SWITCH_REVIEW section 5) predicts the state at CONTROL: tilt 0-7.5 deg, drop 2-4 cm, 0.3-0.7 rad/s; large departures from that mean the
   sim model or Isaac has changed.
5. Acceptance: 0 failures of 300 (upper bound 1.2 %), or at most 2 where each failure is explained by a sim artefact (rt, port clash) that
   is re-run and passes. One unexplained failure: stop and read the plot (`handover/plot_runs.py`) before any further trial.

## Campaign C: the full chain, N = 50

What it measures: lying -> the scripted get-up v9 driven by the ROBOT-SIDE RUNNER (`runner/getup_scripted.py` ScriptedRunner on
`runner/getup_runner.py`, unchanged) with its gate, `.status` check, ZMQ start sender and take-back -> patched deploy -> SONIC idle 10 s.
This is the only harness in which the runner's gate and `sonic_start.py` meet the real deploy binary.

Harness (existing): `scripted/run_isaac_runner.sh NAME TRAJ N [ABORT_LIST] [SEED]` -> `scripted/handover_runner.py` with
`scripted/handover_plugin.py:make`. It loads `runner/layout_scripted_g1.yaml`, so the trajectory must be the pinned v9.

```bash
cd /var/lib/sim-cache/work/standup_overnight/scripted
TRAJ=$PWD/traj/getup_v9.npz        # sha256 8000e3d24e260611eafb67f30fb10106fb75e51ea11ef750e2e7e88a7a45982c; getup.npz is NOT in the import
sha256sum $TRAJ
PAIRS= ./run_isaac_runner.sh chain_v9_a $TRAJ 25 "" 5001
PAIRS= ./run_isaac_runner.sh chain_v9_b $TRAJ 25 "" 5002
```

(Two chunks of 25 to stay under the guard's 3000 s default timeout; `TMO=6000` for one chunk of 50. About 60-70 s per trial.)

Pass criteria for C:

1. Conditional switch result: of the trials that reached the gate, every one is a harness PASS and satisfies S's criteria 2-4. Report
   `P(gate reached)` and `P(PASS | gate reached)` separately: the 2 failures in the earlier 8/10 run were both `runner_gate_not_opened`
   (get-up failures at row 543: rolled sideways onto the front), not switch failures.
2. Runner invariants, from the runner log / status file of each trial that reached the gate:
   * phase sequence `RAMP, POLICY, HOLD_FOR_SONIC, GATE_OPEN, RELEASED`, exit 0, no fault;
   * zero runner commands after the touch except the take-back (there must be none in a good run);
   * ZMQ: first `start` sent at the touch (`first_start_t - gate_t` < 10 ms; `SonicStarter.summary()`), IDLE planner flowing before it;
   * gate -> first foreign `rt/lowcmd` < 60 ms (the runner's real budget, SWITCH_REVIEW section 2); report the distribution;
   * deploy log: `config`, `mode: standing start ... gated`, `loaded` lines in order, then `pose captured`, `Init Done`, `transitioning to CONTROL`.
3. Get-up success rate of v9 under the runner: informational (earlier: 8/10 and 18/20 randomised), not part of the switch claim.
4. Acceptance: no unexplained failure after the gate; N=50 only supports "the wiring works with the real runner code", not a rate.

## Add before running (cheap, high value)

* Log gate -> first command and `Init Done` -> first policy command with sim timestamps in the harness result (the JSON already has
  `deploy_exit`, `gate_status`, `status_before_gate`, `deploy_standing_start`).
* One Isaac trial with the take-back path: `handover_sim.py --gap-ms 70` (silence between the get-up's last command and the gate opening)
  and one at 100 ms, to see what the sim does when the runner's silence limit is exceeded.
* Do NOT use `--no-gate`, the stock ramp (`--ramp 0`) or `E2/EW` lines as a baseline here.

What this campaign cannot show: the Jetson's timing (model load, thread start, TensorRT first inference), real motor behaviour after
the last command (hold or passive), real friction, Dex3. Those are S1/S4 measurements on the robot (SWITCH_REVIEW section 2).

## Changes since this file was written (2026-12-11, branch standup-demo; read before running S or C)

* The gate now also checks arm (0.30 rad) and waist (0.15 rad) distance from SONIC's default and uses the runner's FK for the height; the harness
  `handover_common.py` takes both from `runner/gate_spec.py`. The Isaac stand-in "gate-time state" therefore differs slightly from the earlier S runs
  (FK height reads up to a few cm higher than before for large leg deviations). Re-run Campaign S with the new code; do not compare to old numbers.
* Campaign C: `scripted/handover_runner.py` runs the new runner. REPOSITION is OFF there by default (`STANDUP_REPOSITION=off`: the Isaac start is the plan's own
  lying pose and the validated plan clock is kept). To exercise it too: `STANDUP_REPOSITION=on PAIRS= ./run_isaac_runner.sh chain_v9_rep $TRAJ 25 "" 5003`.
* The runner now alarms after the release (exit 5, `alarms` in the status file): add "no alarm" to the criteria of C; `no_control` appears when the deploy
  log has no CONTROL line within 0.60 s of its first command.

