# Stand-up (get-up from lying + hand-over to SONIC)

Imported 2026-12-11 from the overnight stand-up work on Ramszesz (`~/work/standup_overnight`, not versioned there): source, docs,
the v8/v9 get-up trajectories and the SONIC standing-start patch. Logs, frames, results, Isaac run data and Python deps were left
behind (they stay on Ramszesz). The first commit is the import untouched; every change after it is a normal diff.

| folder | what | state at import |
|---|---|---|
| `scripted/` | keyframe get-up, numpy player (balancer, retry), MuJoCo sim `gsim.py`, CMA-ES optimiser, evaluation | v9 = `traj/getup_v9.npz` (sha256 pinned in the layout): MuJoCo 184/200 randomised; Isaac randomised 18/20 (v9), 15/20 (v8) |
| `runner/` | the ROBOT-side runner (`getup_scripted.py` on `getup_runner.py`), gate, ZMQ start sender `sonic_start.py`, tests | 200+ tests; MuJoCo closed loop v9 4/5; Isaac with this runner (v8) 8/10 |
| `handover/` | Isaac hand-over harness, the SONIC deploy patch `sonic_standing_start_v3.patch`, PROTOCOL.md | v3 patch: 10/10 hand-overs from scripted v8 at real time |
| `sonic_ref/` | SONIC tracking a get-up reference clip | 10/17 stood in Isaac, 5/5 kept standing after the planner took over |
| `policy/` | RL get-up policy (Isaac Lab) | stands but twisted (hand-over gate 0/20): not used |
| `deploy_copy/patch_work/` | the script that applies the standing-start patch to a deploy checkout | |

Read first: `OPUS_REVIEW.md` (independent review, GO/NO-GO per robot stage), `scripted/STATUS.md`, `handover/STATUS.md`,
`runner/STATUS.md`, `runner/ROBOT_TEST_PLAN.md`. Paths inside the imported files are Ramszesz paths; they are replaced as the
files are touched.

## Demo path, as changed on branch `standup-demo` (2026-12-11)

* The robot is placed on its back; `runner/reposition.py` moves the limbs to the plan's row 0 (slow, low gains, bounded time, aborts if the body rolls,
  refuses front/side), then the plan runs, then the hand-over. Read `handover/SWITCH_REVIEW.md` section 6 (what was fixed) and
  `runner/ROBOT_TEST_PLAN.md` "Demo path" (the stages S0-S4).
* The runner and the SONIC deploy run on the SAME host, the Jetson (PROTOCOL section 6); the runner enforces it.
* One gate definition: `runner/gate_spec.py` (docs tables are generated: `python3 runner/gate_spec.py --update-docs`).
* After the release the runner only watches (alarms, exit code 5); it never publishes again.

