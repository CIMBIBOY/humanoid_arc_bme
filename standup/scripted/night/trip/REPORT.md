# trip: stress environment + safety loop (agent "trip", condensed by the orchestrator)
Files: env.py (TripSim: obstacles, bumps, slope, Push/Tether), ctl.py (Stand, LegIK, WalkProgram), loop.py, survival.py,
tune_step.py + step_params.json, run_final.sh, test_trip.py (10 pass). Mandatory tests: 46 passed, 1 skipped.
Run: ./run_final.sh BACK.npz [FRONT.npz|-] [none|damp|PATH.py] [OUT_PREFIX]  (50 ep x 3 cycles, seed 11, floor full)
Push survival of the standing balancer: 100% up to 8 N*s, 50% at ~14-17 N*s, 0% at 30 N*s.
Fall poses from pushes: ~86% prone in the loop baseline -> the front plan is critical.
Trips: no walker in MuJoCo; scripted one-leg arc step + forward impulse 6-16 N*s; obstacle/tether do not raise the fall
rate above the impulse-only control (the blocked foot acts as a prop). Trips = forward one-leg-stance falls, not calibrated.
Baseline (candA9 back, no front plan, damp, 20x3, seed 11): 21 falls / 57 events, 2/21 falls end standing again;
candA9 supine get-up 31/115 attempts (first-attempt ~65%); hands touch the floor in 79% of candA9 attempts in this env.
WIP fall_guard (07:04): 0 falls saved, 13 falls induced in step/trip events (capture-point detector fires in one-leg stance).
Caveats: self-collision off by default (with it on candA9 gets up 11/283); impact forces comparable only within this env.
