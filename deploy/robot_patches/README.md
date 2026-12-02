# Patch for the robot tree (branch sensor-stack-groot-ui, commit f43f82d)

`robot_patch_deadman_and_lidar3d.patch` (2026-12-02), made against the 24 files the robot session sent (`robot_code_f43f82d.tgz`); `git apply --check` is clean on them plus tests/onboard/test_operator.py of the base commit 61c747a (the robot tarball did not contain the tests; if the robot edited that test file, drop its hunk).

Apply on the robot: `cd ~/humanoid_arc_bme && git apply --check robot_patch_deadman_and_lidar3d.patch && git apply robot_patch_deadman_and_lidar3d.patch`

Contents
1. SAFETY: `deadman_action: inhibit` (config/robot_runtime.yaml): a heartbeat gap > deadman_timeout_s (0.3 s) now zeroes the command at once and keeps the robot ARMED and standing; motion again only after a heartbeat with held=false. A late heartbeat that arrives between two control ticks is handled inside `Supervisor.heartbeat` (review HIGH-1). Inhibit lasts at most `inhibit_max_s` (8 s), then the old `deadman_timeout` disarm (review HIGH-2). All other disarm reasons (link_lost, state_stale, tilt, faults) are unchanged. Sonnet review done 2026-12-02; its HIGH/MEDIUM/LOW findings are fixed in this version except MEDIUM-1 (a heartbeat WITHOUT `seq` is still accepted: only the real UI sends seq).
2. UI heartbeat: up to 3 requests in flight, 600 ms timeout (also over the body read), monotonic `seq` per page (the server drops reordered older frames).
3. `min_loop_hz: 40` (preflight + UI "no control loop"); the real loop ran 44-49 Hz on 2026-12-02.
4. `LidarDistance.peek()/view3d()` (read-only), `GET /api/lidar3d`, and a "live scan + guard" layer in the 3D map: scan points, the guard's zone, the returns behind its reading (red, the used ones big), the returns it ignores inside min_range (magenta).
Tests: tests/onboard/test_operator.py (6 new deadman tests), tests/onboard/test_lidar_distance_view.py (7).
NOT TESTED: the page (app.js / index.html) has never run in a browser. Open the 3D map first and check the scan layer; `live scan + guard` checkbox turns it off.

## One-trip test package (2026-12-02)
- `robot_selftest.py`: phases A (read-only), B (armed, standing, zero commands: deadman + STOP), C (short supervised walk). Tested against the real web server + supervisor in `tests/onboard/test_robot_selftest.py`.
- `analyze_run.py`: summary of a robot run folder.
- `capture_guard.py`: just the guard snapshots.
See `docs/ROBOT_TEST_PLAN.md`.
