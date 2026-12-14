# Night run 2026-12-13: get-ups, fall protection, trip loop (MuJoCo, self-collision ON, calibrated model)
Integration tree: /home/satiadmin/isaacsim/wt_night_front (branch standup-night-front, UNCOMMITTED). All tests: 346 passed, 10 skipped.
v9, candA9 and all earlier plans play bit-identically (checked). Nothing ran on the robot or in Isaac.

## Plans
| plan | start | stood | hands |
|---|---|---|---|
| getup_back_v1 | supine | 20/20 on 8 of 9 sets (U0 18, D4 17) | floor ~2.2 s, body ~2.1 s per run |
| getup_back_v2w | supine | 20/20 on all 9 sets | as v1 |
| getup_back_v2 | supine | 20/20 on 6 sets, 19/20 U0, U1; 18/20 D4 | floor ~0.25 s (landing of sit-up), body ~0.03 s |
| getup_front_v1b (roll + back_v1) | prone | 236/240 | roll part clean, back part as v1 |
| getup_front_v2b (roll + back_v2) | prone | P0 20, P1 20, P2 19 /20 | roll clean, back part as v2 |
Kneeling route prone->kneel works hands-free; kneel->half-kneel not solved (see night/front/REPORT.md).

## Fall guard (scripted/fall_guard.py, spec night/fall/final_spec_v2.json)
Fires on all real falls, 0 false alarms (standing, small pushes, stepping, real standing logs).
Hands clean after fire: 69/85 held-out mixed falls (v1 53/85); with the recommended standing arm posture 72/85.
Head acc median 30 -> 17-20 g, torso force max ~7.2 -> ~3.5 kN on pelvis-push sets.
Recommended standing arm posture (for SONIC): shoulder roll +-0.65 rad (now 0.2), pitch 0.2, elbow 0.6: removes thumb-hip contact
(91/91 -> 0) at equal fall rate. Do not push arms forward (more falls).

## Final loop (night/trip/final_v2.md): back_v2 + front_v2b + fall_guard v2, 50 ep x 3, floor friction/slope/bumps
149 events, 108 falls (all caught, 0 false alarms, 2 induced vs no-reflex), 98/108 falls ended standing again,
139/149 cycles complete. Get-up after a real fall: supine 133/210 attempts, prone 11/12, propped 8/19.
Hands: get-up median floor 0.27 s / self 0.03 s (was 2.24/1.87 with back_v1); fall phase floor 14/108, self 62/108.

## Round 3 (hands), 2026-12-13 evening. Tests 371 passed, 10 skipped.
- getup_back_v3: stood 20/20 on E0-E3, F0, U0-U2, N0, N1 (D4 17/20). Hand-free AND stood: 18-19/20 on training sets
  (20/20 ignoring contacts in the first 0.2 s caused by the random start pose), U0 20, U1 17, U2 15, N0 18, N1 18 /20
  (verified by the orchestrator: N0 18/20, U2 15/20). Key fix: waist forward 0.15-0.3 rad while the arms lift at the sit-up landing.
- getup_front_v3b (roll + back_v3): stood 60/60 per set, hand-free 53-55/60.
- fall_guard spec v3: whole-event hands-free 76/85 held-out (v2 71), v3b with finger curl 78/85; 0 induced, 0 false alarms.
  Requires the wider standing arm posture (shoulder roll +-0.65).
- Loop (night/trip/final_v3.md; stand = back_v3 end pose, NOT the wider posture): 112 falls, all caught, 0 false alarms,
  3 induced; 94/112 got up again; get-up hand contact median 0.00 s (floor in 108/259 attempts from landed poses);
  fall-phase self contact 65/112 (thumb-hip with the old standing posture).
Remaining: start-pose contacts, get-up from arbitrary landed poses, forward-diagonal falls grazing, SONIC stand posture, Dex3 finger commands.
