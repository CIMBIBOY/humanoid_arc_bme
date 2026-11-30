# Safety bench (day-1 S-1..S-7) - `scripts/safety_bench.py`

Automates INSTALL_CHECKLIST section 5 for OUR stack with the **SONIC deploy NOT running**. Read-only ZMQ sniffer on `tcp://127.0.0.1:5556`
plus an HTTP client of the running `serve` (arm with the typed code, 10 Hz heartbeat thread, HOLD, `/api/stop`, deadman).
It never starts `serve`; S-7 kills it only with `--allow-kill --serve-pid`. Stdlib + pyzmq only, python >= 3.10.

## Jetson commands

The bench runs with the SONIC deploy STOPPED. serve's own ARM checks (review P4 BLOCKER-A) then refuse to ARM by design: with
`groot.deploy_identity: proc` ARM is refused when no deploy process is found in /proc ("SONIC deploy not found"), and with a missing facing-state file
(`groot.facing_state_path`) ARM is refused until `--deploy-restarted`. So the bench needs its OWN COPY of the config (never edit the real one):
`groot.deploy_identity: none` and `groot.facing_state_path` pointing to a scratch file (NOT ~/g1_runs/facing_state.json: the bench would overwrite the
operator's real facing reference), started with `--deploy-restarted`. `start_control` stays false (cli default; `/api/status` reports it).

```bash
# one-off: the bench config copy (day-1 copy + 2 lines)
cp -r ~/day1_config ~/bench_config
sed -i 's|^  deploy_identity: .*|  deploy_identity: none|; s|^  facing_state_path: .*|  facing_state_path: /tmp/bench_facing_state.json|' ~/bench_config/robot_runtime.yaml
grep -nE "^  (deploy_identity|facing_state_path):" ~/bench_config/robot_runtime.yaml          # check both lines changed

# terminal 1: the stack (SONIC deploy NOT running; robot on the gantry)
cd $REPO
rm -f /tmp/bench_facing_state.json
G1_RUNTIME_TOKEN="$(cat ~/bench_token)" python3 -m humanoid_arc_bme.onboard.runtime serve --io unitree --iface <if> --groot --deploy-restarted \
    --config-dir ~/bench_config --limits g1_limits_day1.yaml --log-root ~/g1_runs
# (token in ~/bench_token, chmod 600; serve reads it from G1_RUNTIME_TOKEN, never use --token: it shows in ps)

# terminal 2: S-1..S-6 (sends --s3-speed for <= 2 s per step: needs the explicit flag); default stack = stand hold = stream
cd $REPO
nice -n 10 python3 scripts/safety_bench.py --token-file ~/bench_token --deploy-not-running --s3-speed 0.35 --idle-after-stop stream --out ~/day1_safety_bench.json

# S-7 as well (kills serve!; the pid is checked against /api/status "pid"):
python3 scripts/safety_bench.py --token-file ~/bench_token --deploy-not-running --allow-kill --serve-pid <pid of serve> --tests S-7
```
AFTER the bench: stop that serve, start the real one with the REAL config (`deploy_identity: proc`, the real facing file) and, because the deploy was
(re)started after the bench, with `--deploy-restarted` as usual. Never run the bench config against a running deploy.
Without `--deploy-not-running` no velocity command is sent (S-3 skipped, HOLD held with vx=0 elsewhere, exit 3 = incomplete).
Both URLs must be loopback (use the SSH tunnel) unless `--allow-nonlocal`.

## Default stack behaviour (stand hold, `stand_on_disarm="stream"`)
Since 2026-11-27 `serve --groot` streams IDLE after STOP / deadman / disarm until the operator does Reset STOP and re-arms. Use
`--idle-after-stop stream` on the Jetson (the strict check; `either` also passes but would accept the old burst):
```bash
nice -n 10 python3 scripts/safety_bench.py --token-file ~/bench_token --deploy-not-running --s3-speed 0.35 --idle-after-stop stream --out ~/day1_safety_bench.json
```
In stream mode S-4 / S-5 / S-6 pass when: the first IDLE arrives within ~50 ms of the STOP (limit `--first-idle-s` 0.2; for the deadman
within 0.3 + 0.1 s of the last heartbeat), IDLE keeps streaming at ~20 Hz (+-25 %, no gap > 0.25 s) for the whole 3.25 s window, it is
zero-movement with no upper_body_position, and no `command` with `stop=1` is ever seen. The old burst (IDLE ~1.0 s then silence) is
still available with `--idle-after-stop burst` (stack with `stand_on_disarm="burst"`). S-1 in stream mode allows safe IDLE traffic
while disarmed (a stand hold left from earlier) and also silence. S-7 (kill -9) still ends all traffic: the deploy's own 1 s PLANNER_TIMEOUT is the fallback.
Note: the S-6 figure "last heartbeat -> disarm" (~0.31-0.33 s) is the deadman latency, not the burst length; the burst is `deadman_burst_s` (~0.95 s).

## After STOP / disarm / deadman: `--idle-after-stop {burst,stream,either}` (default `either`)
* `burst`: IDLE re-sent ~1.0 s (`--idle-burst-s`, +-25 %) at ~20 Hz (+-25 %), then silence.
* `stream` (stand hold): IDLE keeps streaming at ~20 Hz, no gap > 0.25 s, until re-arm.
* `either`: both accepted; the one seen is reported (`..._idle_after_stop_seen`) with the observed mode of the last 20 messages.
Always: only IDLE / zero-movement planner messages after the trip, no `upper_body_position`, never a `command` with `stop=1`
(also counted over the whole run). In `burst` mode S-1 needs no traffic at all; otherwise traffic while disarmed must be safe IDLE.

## Tests, limits (arguments), exit code
| id | what | measured / limit |
|---|---|---|
| S-1 | disarmed `--s1-seconds` 10 | no messages |
| S-2 | ARM, HOLD not pressed, `--s2-seconds` 5 | planner only IDLE/zero, ~`--idle-rate-hz` 20 +-`--rate-tol` 25 %, no ub, no stop=1 |
| S-3 | HOLD + vx 0.1 for 2 s, release | no movement outside HOLD; release -> zero <= `--release-zero-s` 0.3; speed <= 0.11 |
| S-4 | `/api/stop` with token while armed (moving if allowed) | first IDLE <= `--first-idle-s` 0.2, zero <= `--zero-s` 0.2, post-trip behaviour as above, STOP LATCHED in status |
| S-5 | `/api/stop` without token | as S-4 |
| S-6 | heartbeats stop while HOLD held (`--deadman-action`, see below) | last heartbeat -> disarm and -> zero movement <= `--deadman-s` 0.3 + `--deadman-margin-s` 0.1 (the supervisor trips only when the heartbeat is OLDER than 0.3 s, so the literal 0.3 s cannot be met), reason `deadman_timeout`, then as S-4 |
| S-7 | kill -9 serve while armed | last message <= `--kill-stop-s` 0.25 after the kill; reports worst case = that + 1.0 s PLANNER_TIMEOUT |

Exit: 0 = S-1..S-6 all PASS, 1 = any FAIL, 2 = could not run (token, unreachable, already armed), 3 = no FAIL but a test skipped.
Output: PASS/FAIL table, per-failed-check lines, JSON (`--out`, `--save-messages` adds every sniffed message; the token is never written).
Result ids map to the S-n rows of `results_template.csv`.

## Notes
* The bench does not know if the sniffer is really connected; if S-1 passes but S-2 sees no messages, S-2 fails (that is the sanity check).
* Latencies are measured on the Jetson monotonic clock from the instant the HTTP request is started (conservative: the server sees it slightly later).
* Test: `tests/onboard/test_safety_bench.py` runs it against a local fake stack (FakeRobotIO + the real GrootPlannerController on a loopback ZMQ PUB).

## S-6 and `deadman_action` (shipped default `inhibit` in config/robot_runtime.yaml; code default `disarm`)
`--deadman-action {disarm,inhibit,either}` (default `either` = what `/api/status` supervisor.deadman_action reports; both accepted if it reports none).
* `inhibit` passes when: first IDLE <= 0.3 s + margin (0.1) after the last heartbeat; supervisor stays ARMED with `inhibited` and a "NO HEARTBEAT"
  message; `heartbeat_age_ms` > deadman; a `heartbeat_lost` event in status; planner stays IDLE (~20 Hz), no upper_body_position, no stop=1;
  then a LATE heartbeat with held=true must not move (applied target 0, need_neutral, no moving message; `heartbeat_back` event); after a held=false
  heartbeat need_neutral clears and (with `--deploy-not-running`) motion is accepted again.
* `disarm`: the old behaviour (disarmed <= 0.4 s, reason deadman_timeout, then burst/stream as in S-4).

## Motion speed and the walking dead band (`--s3-speed`, `--min-walk-speed`)
The real config has `groot.min_walk_speed: 0.3`: a command below it is sent as IDLE, so 0.1 m/s shows NO motion (S-3 fails). On the robot use
`--s3-speed 0.35` AND a limits file that allows it (`g1_limits_day1.yaml`, vx_max 0.5; the default firstwalk file caps vx at 0.2 and the heartbeat is refused).
The speed applies to every motion step (S-3, the moving variants of S-4/S-5/S-6), hard cap 0.5 m/s, 2 s per step. The bench prints a WARNING when
`--s3-speed` is below the dead band (taken from `controller_status.min_walk_speed` if the status reports it - currently it does not - else `--min-walk-speed`, default 0.3).
```bash
python3 scripts/safety_bench.py --token-file ~/bench_token --deploy-not-running --s3-speed 0.35 --idle-after-stop stream --out ~/day1_safety_bench.json
```
(serve started with `--limits g1_limits_day1.yaml`). The default 0.1 m/s is only for stacks with min_walk_speed 0 (the test fake config).

## Guards: the bench refuses to ARM / move unless it can show the deploy is stopped (review HIGH-1)
`--deploy-not-running` alone is only a promise, and **every ARM publishes `command(start_control)` when groot.start_control is true**, so with a
running deploy an ARM would START THE POLICY. Therefore, before ANY arm (S-2..S-7, also the non-moving ones; S-1 never arms) and again at every ARM:
1. `ss -tnp state established '( sport = :5556 or dport = :5556 )'`: the client ends on the planner port are listed BEFORE the sniffer connects (baseline);
   the sniffer's own end is the one that appears afterwards (matched by pid when `ss` shows pids, else the single new end), and its local ip:port is pinned.
   Any other client end (also one already there before the bench started) = REFUSED (the flag below never overrides it). Our own end not seen = REFUSED
   (nothing is assumed). Remaining limit: with pids hidden (serve of another user) a deploy that connects in the very same moment as the sniffer shows up
   as TWO new ends and is refused, but one that connects only AFTER the checks is not seen; and /proc only sees the deploy on this host / pid namespace.
2. Process scan of `/proc` (argv0 basename / comm starting `g1_deploy` or `gear_sonic_deploy`; `pgrep -x` is not used: comm is cut at 15 chars): any hit = REFUSED.
3. If `ss` is missing, or `/proc` is not readable, or `--zmq` is not local: the bench cannot show it -> REFUSED unless you pass
   **`--i-confirm-deploy-stopped`** (you vouch for it; a loud banner is printed). Exit code 2, nothing is armed, the JSON says `refused: true`.

### start_control (motion steps)
* The bench reads `controller_status.start_control` from `/api/status` (or notices a `command` with start=1 on the wire, e.g. in S-2's ARM).
  `true` -> motion steps are REFUSED unless `--allow-start-control` (default off; only with the deploy verified stopped).
* Not reported (today's status): motion steps are REFUSED unless you pass `--assume-start-control-false` (a warning is printed): check
  `groot.start_control: false` in `config/robot_runtime.yaml` yourself first.
```bash
nice -n 10 python3 scripts/safety_bench.py --token-file ~/bench_token --deploy-not-running --assume-start-control-false --s3-speed 0.35 --idle-after-stop stream --out ~/day1_safety_bench.json
```

## S-6 stale / out-of-order heartbeat (`seq`)
Heartbeats carry a per-client monotonic `seq` (ms-epoch based, so a restarted bench is never "older"). In S-6, after arming and a release, the bench sends
5 stale held=true heartbeats (the seq from BEFORE the release, vx = the motion speed) at 10 Hz: each must be answered `stale_seq` or with a zero target
and not held, no moving message may appear, and the server's `heartbeat_seq` must not go back. The sub-check runs when `/api/status` reports `heartbeat_seq`
(top level or in `supervisor`); otherwise it is skipped with a note, unless `--force-stale-seq-check` (a server that implements seq but does not report it yet).

Note: the server DROPS a stale held=true heartbeat and does not feed the deadman with it, so the bench follows every stale frame with a fresh released
heartbeat (higher seq, gap <= 0.1 s), and keeps ONE monotonic seq counter for the whole run (normal heartbeats continue above the highest seq sent).
`/api/status` now reports `controller_status.start_control` and `heartbeat_seq`, so `--assume-start-control-false` is only needed against older servers.

## Test isolation
The tests never depend on the host: every bench run in tests/onboard/test_safety_bench.py uses an empty FAKE /proc (`--proc-root`, asserted in `run_bench`),
so the suite passes with or without a real `g1_deploy_onnx_ref` running on the workstation; `test_default_runs_are_isolated_from_real_deploys` starts a
real process with that name and shows the bench refuses with the real /proc while the isolated runs still pass. `ss` is real only for the test's own
ephemeral port (nobody else uses it); the ss logic itself is tested with a faked `port_clients` and a fake `ss` executable (`--ss-path`).
