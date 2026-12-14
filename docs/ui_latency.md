# Keyboard driving latency (operator web UI)

Report from a real-robot drive: keyboard control worked but "was not very responsive". This documents the chain from key press to the SONIC
planner message, what was changed in the robot page's app.js (then `onboard/runtime/web/static/app.js`; since 2026-12-15 the shared page
`humanoid_arc_bme/ui/static/app.js`, served by both the robot and the Isaac server; tests/onboard/test_ui_latency.py checks it), what
is requested from the server side (`work/requests_for_robot_code.md`, section UI-LAT), and the numbers.

## The chain, one delay per link

| # | link | before | after | source |
|---|---|---|---|---|
| 1 | browser key repeat | not used (keys were a Set, so no dependency), but the first state change only reached the robot at the next heartbeat tick | key state from keydown/keyup only; `e.repeat` ignored; OS repeat delay (~0.5 s) never matters | app.js |
| 2 | client send interval | key state was sampled by the 10 Hz heartbeat timer: press 0-100 ms (mean 50) late, release 0-100 ms (mean 50) late; the same timer carried the deadman | immediate send on every key change (1 ms in the node harness), then a 25 Hz drive timer (38 ms mean gap); release: zero at once + 2 more zero frames | app.js |
| 3 | HTTP | one request at a time with a 250 ms timeout; a slow answer blocked the next heartbeat (hbBusy) so a stale command was the next one sent | two independent in-flight slots (drive, heartbeat); busy tick is dropped, a key change cancels the stale request and sends the latest; `fetch(..., keepalive)` | app.js |
| 4 | HTTP round trip | 0.5 ms median on loopback (0.4-0.9); a LAN/Wi-Fi adds 2-30 ms, shown live in the UI ("Command round trip") | same | probe |
| 5 | server accel ramp (operator accel vx 0.5 m/s^2, move_eps 0.02) | 60 ms to cross move_eps from rest; 140 ms to fall back below it on release (stop_factor 3) | requested: 20 ms up (accel 1.5), 0 ms down (release = brake) | model + probe |
| 6 | supervisor | deadman 0.3 s, `need_neutral`, `held` required; not a latency except that a missing heartbeat zeroes the command | unchanged | operator.py |
| 7 | controller sender | 20 Hz, uniform phase: 0-50 ms (mean 25) plus the 50 Hz control tick 0-20 ms (mean 10) | unchanged (request: wake the sender on a brake) | model |
| 8 | SONIC itself | from rest 10 cm in ~0.8 s, 90 % speed in 0.8-1.0 s, IDLE stops in 0.5-0.6 s / 8-19 cm, speed 0 keeps walking 1.2-1.4 s / 22-42 cm; a command <= 0.15 m/s only steps in place (notes_sim.md "SONIC gait test") | cannot be changed here | notes |

Measured on the fake stack (`tests/onboard/ui_latency_probe.py`, firstwalk limits, vx 0.2, 10 trials, requests sent like the new UI sends them):

| quantity | min | median | mean | max |
|---|---|---|---|---|
| HTTP round trip of a heartbeat (ms) | 0.4 | 0.5 | 0.5 | 0.9 |
| velocity request -> first planner message with motion (ms) | 51 | 90 | 81 | 103 |
| release request -> first IDLE planner message (ms) | 139 | 153 | 153 | 192 |

Model (the real `RateLimiter` at 50 Hz + uniform 20 Hz sender phase), server share only:

| server setting | start mean / max (ms) | stop mean / max (ms) |
|---|---|---|
| now: accel 0.5, stop x3 (model; measured 81 / 103 and 153 / 192) | 95 / 130 | 175 / 210 |
| accel 1.5 | 55 / 90 | 95 / 130 |
| accel 1.5 + release = brake | 55 / 90 | 35 / 70 |

Client share (old vs new), key event -> request on the wire: old mean 50 ms, max 100 ms for press and for release; new about 1 ms (node
harness with a fake `fetch`, 5 ms fake RTT: first held frame 1 ms after keydown, 38 ms mean gap, zero 0 ms after keyup and after window blur).

Total, key event to first planner message that asks for motion: old about 50 + 81 = 130 ms mean (max ~200 ms), new 1 + 81 = 82 ms mean
(55 ms with the requested accel), and the stop: old 50 + 153 = 200 ms (max ~290 ms), new 1 + 153 = 154 ms (36 ms with release = brake). These are
tens to a few hundred ms. SONIC's own 0.8-1.0 s start and the speed it actually delivers dominate what the driver feels, so:

- With the first-walk envelope (vx_max 0.2) SONIC delivers only about 0.10 m/s, and the old default slider (50 %) commanded 0.10 m/s, which in the
  gait test is "stands / steps in place". The slider now defaults to 100 % and shows the commanded m/s; request 4 (operator speed floor 0.2) makes any
  key press a real step. Going faster than 0.2 needs the two independent limit edits and a safety decision, not a UI change.
- Stopping from IDLE is 2-3x shorter than stopping from speed 0 (request 1).

## What the UI does now (app.js)

- Keys: W/S forward/back, A/D turn, Q/E sideways (unchanged), arrow keys as aliases. State only from keydown/keyup; auto-repeat ignored; arrow
  keys do not scroll; Ctrl/Alt/Cmd+key counts as release (macOS swallows the keyup).
- Drive timer 25 Hz (`DRIVE_MS = 40`) while any input is held; a key change sends immediately; the release sends a zero immediately and 2 more zero
  frames. All inputs (keys, joystick, hold button) use the same path.
- Heartbeat timer 10 Hz (`HB_MS = 100`) always, with its own request slot; it skips a beat only when a drive frame went out in the last 60 ms. Both
  carry the command in the body of `/api/heartbeat` (the server has no separate velocity endpoint), built at send time from the latest state.
- Request-in-flight guard per slot (250 ms timeout): a busy slot drops the tick; a key change aborts the stale request and sends the latest.
- Blur, `pagehide`, `visibilitychange`, focus moving into a text box and modifier chords all release every input and send a zero at once.
  A hidden tab still stops its heartbeat (deadman disarms), as before.
- "Command round trip" (last and running average, dropped-tick count) and "Last accepted command" (age, red above 250 ms, "(zero)" if it was a
  release) in the Safety card.
- Request budget while a key is down: 25 drive + 4 status + 2 camera = ~31 req/s against the server limit of 40 per IP.

## Tests and tools

- `tests/onboard/test_ui_latency.py`: static checks of app.js (timers, keyup/blur/visibility/focus handlers, in-flight slots, keepalive, rate budget)
  and the request-to-planner latency on the fake stack (bounded by the model).
- `python tests/onboard/ui_latency_probe.py --trials 10 --json out.json`: the measurement behind the table; loopback only.
- Not covered: a real browser (none available here; app.js passes `node --check` and a fake-DOM run of the key paths), key-event timing on the
  operator's machine, Wi-Fi jitter. On the robot: open the page, watch "Command round trip" and "Last accepted command" while driving.
