// G1 operator page. One page for two backends: the robot runtime's web server (onboard/runtime/web/server.py) and the Isaac UI server
// (isaac/ui/server.py). GET /api/capabilities says which backend answers and which panels it supports; every backend-specific request goes
// through the API layer below. No external libraries: the simulator's 3D view (view3d.js) loads the pinned three.js from its own server,
// the robot's map view (map2d.js) is plain canvas.
//
// Safety rules kept from both pages:
// - STOP (button, Esc, Space, R) works without the token, is re-sent until the server confirms it, and also reaches the behaviour supervisor
//   (the server forwards it).
// - Robot: hold to run (pad, drive keys, HOLD TO RUN / G in curvature mode), no heartbeat from a hidden tab (deadman), never a blocking
//   window.confirm/prompt (it would freeze the heartbeat): confirmations are in-page (ask()).
// - Simulator: the heartbeat is clocked by a worker (hbworker.js) so a background tab does not starve it.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (x, d = 2) => (x === null || x === undefined ? "-" : Number(x).toFixed(d));
const clampv = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
function toast(t, ms) { const e = $("toast"); e.textContent = t; e.style.display = "block"; clearTimeout(toast.t); toast.t = setTimeout(() => { e.style.display = "none"; }, ms || 2600); }
// one request at a time per poller: a fast poll over a slow link must not queue the operator heartbeat behind it
function single(fn) { let b = false; return async () => { if (b) return; b = true; try { await fn(); } finally { b = false; } }; }
function chip(id, text, cls) { const e = $(id); e.className = "chip " + (cls || ""); e.querySelector("span").textContent = text; }
function kv(el, rows) { el.innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join(""); }
function li(text, cls) { const e = document.createElement("li"); e.textContent = text; if (cls) e.className = cls; return e; }

// =================================================================== token (URL fragment #token=..., never sent to the server)
const clientId = "ui-" + Math.random().toString(36).slice(2, 10);
let token = "";
{
  const m = location.hash.match(/token=([^&]+)/);
  if (m) {
    token = decodeURIComponent(m[1]);
    try { sessionStorage.setItem("g1token", token); } catch (e) { /* storage blocked */ }
    history.replaceState(null, "", location.pathname);
  } else {
    try { token = sessionStorage.getItem("g1token") || ""; } catch (e) { token = ""; }
  }
}
function askToken(why) { $("tokencard").hidden = false; if (why) $("tokenwhy").textContent = why; }
$("tokenset").onclick = () => {
  token = $("tokenin").value.trim();
  try { sessionStorage.setItem("g1token", token); } catch (e) { /* ignore */ }
  $("tokencard").hidden = !!token;
  if (token && !CAPS) boot();
};
$("tokenin").addEventListener("keydown", (e) => { if (e.key === "Enter") $("tokenset").click(); });

// =================================================================== API layer
// api() never throws: {ok, status (0 = no answer), j (parsed JSON or null)}. The abort timer also covers the body read.
async function api(path, body, ms) {
  const ac = new AbortController(), t = setTimeout(() => ac.abort(), ms || 2500);
  const headers = { "Authorization": "Bearer " + token, "X-Client": clientId };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  try {
    const r = await fetch(path, { method: body === undefined ? "GET" : "POST", headers, cache: "no-store",
      body: body === undefined ? undefined : JSON.stringify(body), signal: ac.signal });
    let j = null; try { j = await r.json(); } catch (e) { /* not JSON */ }
    if (r.status === 401) askToken("The server refused the token: paste the one it printed.");
    return { ok: r.ok, status: r.status, j };
  } catch (e) { return { ok: false, status: 0, j: null }; } finally { clearTimeout(t); }
}
async function bin(path, ms) {
  const ac = new AbortController(), t = setTimeout(() => ac.abort(), ms || 3000);
  try { const r = await fetch(path, { headers: { "Authorization": "Bearer " + token, "X-Client": clientId }, cache: "no-store", signal: ac.signal });
    return r.ok ? { buf: await r.arrayBuffer(), frame: r.headers.get("X-Frame") } : null; }
  catch (e) { return null; } finally { clearTimeout(t); }
}
const reason = (r) => (r && r.j && (r.j.reason || r.j.error || r.j.detail)) || (r && r.status === 0 ? "no answer" : r ? "HTTP " + r.status : "no answer");

let CAPS = null, ROBOT = false;
const has = (p) => !!CAPS && CAPS.panels.includes(p);
const API = {
  arm: async () => {
    if (!ROBOT) return api("/api/arm", {});
    // robot: one click, the server still runs its two-step protocol (request -> typed phrase -> confirm); the page does both (operator 2026-11-13)
    const r = await api("/api/arm/request", {});
    if (!r.ok) return r;
    return api("/api/arm/confirm", { text: r.j.type_this });
  },
  disarm: () => api("/api/disarm", {}),
  clearMemory: () => (ROBOT ? api("/api/obstacle/clear_memory", { confirm: "CLEAR MEMORY" }, 4000) : api("/api/clear_memory", {}, 4000)),
  camera: (name) => (ROBOT ? `/api/camera/${encodeURIComponent(name)}.png` : `/api/img/${encodeURIComponent(name)}.jpg`),
  behaviour: (op, body) => (op === "status" ? api("/api/behaviour/status", undefined, 1500) : api("/api/behaviour/" + op, body || {}, 2500)),
};

// =================================================================== in-page confirmation (never window.confirm: it freezes the heartbeat)
let askOpen = null;
function ask(text, phrase) {
  if (askOpen) askOpen(false);
  $("ask-text").textContent = text + (phrase ? `\n\nType ${phrase} to confirm.` : "");
  const inp = $("ask-input"); inp.hidden = !phrase; inp.value = "";
  $("ask").hidden = false;
  if (phrase) inp.focus(); else $("ask-ok").focus();
  return new Promise((done) => {
    askOpen = (ok) => { askOpen = null; $("ask").hidden = true; done(ok && (!phrase || inp.value.trim() === phrase) ? (phrase || true) : false); };
  });
}
$("ask-ok").onclick = () => askOpen && askOpen(true);
$("ask-no").onclick = () => askOpen && askOpen(false);
$("ask-input").addEventListener("keydown", (e) => { if (e.key === "Enter") $("ask-ok").click(); });

// =================================================================== STOP (no token needed, retried, confirmed; reaches the supervisor too)
let stopSeq = 0;
async function stop() {
  releaseAll(); $("latch").checked = false;
  if (askOpen) askOpen(false);
  const seq = ++stopSeq, msg = $("armmsg");
  msg.textContent = "STOP sending..."; msg.className = "msg stopwait";
  // robot: an unconfirmed STOP after 300 ms says so (use the remote); the simulator answers at its next step, so it gets more time
  const tryMs = ROBOT ? 300 : 600, tries = ROBOT ? 5 : 4;
  const warn = setTimeout(() => { if (seq === stopSeq && msg.className !== "msg stopok") { msg.textContent = "STOP NOT CONFIRMED: use the remote"; msg.className = "msg stopfail"; } }, ROBOT ? 300 : 1500);
  for (let i = 0; i < tries && seq === stopSeq; i++) {
    const ac = new AbortController(), t = setTimeout(() => ac.abort(), tryMs);
    try {
      const r = await fetch("/api/stop", { method: "POST", signal: ac.signal, headers: token ? { "Authorization": "Bearer " + token, "X-Client": clientId } : {} });
      const j = await r.json();
      if (r.ok && j && j.confirmed) {
        clearTimeout(warn); autoRun = null;
        msg.textContent = ROBOT ? "STOP CONFIRMED (" + j.state + ", latched)" : "STOP confirmed. Arm to run again."; msg.className = "msg stopok";
        watchSupStop(seq, j.behaviour_seq, msg.textContent);
        return;
      }
    } catch (e) { /* retry */ } finally { clearTimeout(t); }
  }
  clearTimeout(warn);
  if (seq === stopSeq) { msg.textContent = "STOP NOT CONFIRMED: use the remote"; msg.className = "msg stopfail"; }
}
$("stop").onclick = stop;
// the server forwards every STOP to the behaviour supervisor (retried for a few seconds); its result is shown next to the STOP answer
let supStop = null;            // {text, cls, at}: the last forward's result, shown in the behaviour chip for a while
async function watchSupStop(seq, bseq, base) {
  if (!bseq || !token || !has("behaviour")) return;
  for (const t0 = Date.now(); Date.now() - t0 < 6000;) {
    await sleep(300);
    const r = await API.behaviour("status"), ls = r.j && r.j.last_stop;
    if (!(ls && ls.seq >= bseq && ls.result !== "pending")) continue;
    const text = ls.result === "stopped" ? "supervisor: stopped" : ls.result === "refused" ? "supervisor answered: " + ((ls.reply && ls.reply.error) || "refused")
      : "supervisor NOT reached";
    supStop = { text, cls: ls.result === "not reached" ? "bad" : ls.result === "stopped" ? "ok" : "warn", at: Date.now() };
    if (seq === stopSeq && $("armmsg").className === "msg stopok") $("armmsg").textContent = base + " · " + text;
    $("bh-msg").className = ls.result === "stopped" ? "msg stopok" : "msg bad"; $("bh-msg").textContent = "STOP sent; " + text + ".";
    BH = r.j; renderBehaviour(BH);
    return;
  }
}

// =================================================================== inputs: keys, analog pad (robot page), button pad (sim page), HOLD
const keys = new Set(), DRIVE_KEYS = ["w", "s", "a", "d", "q", "e"];
let pad = null;            // analog pad {x: turn, y: forward} in [-1, 1] while pressed
let padKey = null;         // the button pad key held
let holdBtn = false;       // HOLD TO RUN pressed
let mode = "ros";          // heartbeat mode: robot = the Drive tab (teleop | curvature | waypoints | ros); sim = ros | waypoints (teleop while driving)
const isTyping = () => {
  const ae = document.activeElement;
  if (!ae) return false;
  return ae.tagName === "TEXTAREA" || (ae.tagName === "INPUT" && !["checkbox", "range", "button"].includes(ae.type));
};
document.addEventListener("keydown", (e) => {
  const typing = isTyping();
  if (e.key === "Escape" || (!typing && (e.code === "Space" || e.key === "r" || e.key === "R"))) { e.preventDefault(); stop(); return; }
  if (document.activeElement && document.activeElement.tagName === "SELECT") return;     // its own arrows / letters, not driving
  if (typing || askOpen) return;
  const k = e.key.toLowerCase();
  keys.add(k);
  if (DRIVE_KEYS.includes(k) || k === "g") e.preventDefault();
});
document.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
// every held input is released when the page loses focus, is hidden or is left: a key-up the page never sees would keep the last velocity
function releaseAll() {
  keys.clear(); pad = null; padKey = null; holdBtn = false; $("hold").classList.remove("on");
  document.querySelectorAll("#keypad button.on").forEach((b) => b.classList.remove("on"));
}
window.addEventListener("blur", releaseAll);
document.addEventListener("change", (e) => { if (e.target.tagName === "SELECT") e.target.blur(); });   // back to the keys at once
window.addEventListener("pagehide", releaseAll);
document.addEventListener("visibilitychange", () => { if (document.hidden) releaseAll(); });

const hold = $("hold");
hold.addEventListener("pointerdown", (ev) => { ev.preventDefault(); try { hold.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ } holdBtn = true; hold.classList.add("on"); });
const holdUp = () => { holdBtn = false; hold.classList.remove("on"); };
hold.addEventListener("pointerup", holdUp); hold.addEventListener("pointercancel", holdUp); hold.addEventListener("lostpointercapture", holdUp);
window.addEventListener("pointerup", holdUp);
document.querySelectorAll("#keypad button").forEach((b) => {
  b.addEventListener("pointerdown", (e) => { e.preventDefault(); padKey = b.dataset.k; b.classList.add("on"); });
  const up = () => { padKey = null; b.classList.remove("on"); }; b.addEventListener("pointerup", up); b.addEventListener("pointerleave", up); b.addEventListener("pointercancel", up);
});
const padEl = $("pad"), pctx = padEl.getContext("2d");
function padPos(ev) {
  const r = padEl.getBoundingClientRect();
  let x = ((ev.clientX - r.left) / r.width) * 2 - 1, y = -(((ev.clientY - r.top) / r.height) * 2 - 1);
  const n = Math.hypot(x, y); if (n > 1) { x /= n; y /= n; }
  return { x, y };
}
padEl.addEventListener("pointerdown", (ev) => { padEl.setPointerCapture(ev.pointerId); pad = padPos(ev); });
padEl.addEventListener("pointermove", (ev) => { if (pad) pad = padPos(ev); });
const padUp = () => { pad = null; };
padEl.addEventListener("pointerup", padUp); padEl.addEventListener("pointercancel", padUp); padEl.addEventListener("lostpointercapture", padUp);
function drawPad() {
  const w = padEl.width, h = padEl.height;
  pctx.clearRect(0, 0, w, h);
  pctx.strokeStyle = "#2c333b"; pctx.beginPath(); pctx.moveTo(w / 2, 0); pctx.lineTo(w / 2, h); pctx.moveTo(0, h / 2); pctx.lineTo(w, h / 2); pctx.stroke();
  const p = pad || { x: 0, y: 0 };
  pctx.fillStyle = pad ? "#5b9dff" : "#3a434e";
  pctx.beginPath(); pctx.arc(w / 2 + p.x * w / 2 * 0.9, h / 2 - p.y * h / 2 * 0.9, 18, 0, 2 * Math.PI); pctx.fill();
}
// the operator's drive input, normalised: fx forward, fy left, fw turn left (each -1..1); src none | pad | buttons | keys
function driveInput() {
  if (pad) return { fx: pad.y, fy: 0, fw: -pad.x, src: "pad" };
  const k = padKey ? new Set([padKey]) : keys;
  if (!DRIVE_KEYS.some((c) => k.has(c))) return { fx: 0, fy: 0, fw: 0, src: "none" };
  return { fx: (k.has("w") ? 1 : 0) - (k.has("s") ? 1 : 0), fy: (k.has("a") ? 1 : 0) - (k.has("d") ? 1 : 0),
           fw: (k.has("q") ? 1 : 0) - (k.has("e") ? 1 : 0), src: padKey ? "buttons" : "keys" };
}

// speed and turn sliders scale the backend's own limits
const MIN_WALK = 0.3;     // m/s: SONIC does not step below this (measured on the robot)
const env = () => (status && status.limits) || { vx_min: 0, vx_max: 0, vy_max: 0, wz_max: 0 };          // robot limits
const simLim = () => (S && S.limits) || [0.2, 0.1, 0.3];                                               // sim limits [vx, vy, wz]
const scale = () => clampv(Number($("spd").value) / 100, 0, 1);
const tscale = () => clampv(Number($("trn").value) / 100, 0, 1);
function renderSliders() {
  const vmax = ROBOT ? env().vx_max : simLim()[0], wmax = ROBOT ? env().wz_max : simLim()[2];
  const v = vmax * scale(), w = wmax * tscale();
  $("spdv").textContent = `${$("spd").value}% = ${v.toFixed(2)} m/s`;
  $("trnv").textContent = `${$("trn").value}% = ${w.toFixed(2)} rad/s (${Math.round(w * 57.3)}°/s)`;
  $("spdwarn").textContent = v < MIN_WALK ? (vmax < MIN_WALK ? `the limits file caps forward at ${vmax.toFixed(2)} m/s: the robot will not step` : "too slow: robot will not step") : "";
}
$("spd").oninput = renderSliders; $("trn").oninput = renderSliders;
for (const id of ["cv", "ck"]) $(id).oninput = () => { $(id + "val").textContent = id === "ck" ? (Number($(id).value) / 100).toFixed(2) : $(id).value; };

// robot: velocity is non-zero ONLY while the pad is pressed or a drive key is held (no persistent slider as a motion source)
function teleopCmd() {
  const e = env(), s = scale(), d = driveInput(), held = d.src !== "none";
  // reverse is all or nothing: the speed slider scaled it below the 0.3 m/s the robot starts walking at (2026-12-14: S never stepped).
  // A stick pushed only slightly back (sideways, turning) does not reverse.
  const vx = !held ? 0 : d.fx >= 0 ? clampv(d.fx * e.vx_max * s, e.vx_min, e.vx_max) : d.fx < -0.3 ? e.vx_min : 0;
  return { mode: "teleop", held, vx, vy: held ? clampv(d.fy * e.vy_max * s, -e.vy_max, e.vy_max) : 0,
           wz: held ? clampv(d.fw * e.wz_max * tscale(), -e.wz_max, e.wz_max) : 0, src: d.src };
}
$("fback").onchange = () => setWalk({ follow_back: $("fback").checked });
$("farm").onchange = () => setWalk({ follow_arm: $("farm").value });
$("ffirm").onchange = () => setWalk({ follow_firm: $("ffirm").value });
const setFollow = async (mode) => {
  const r = await api("/api/follow", { mode }, 2000);
  if (!r.ok) { $("fmsg").textContent = "refused: " + reason(r); $("fmode").value = "off"; }
  $("fmode").blur();
};
$("fmode").onchange = () => setFollow($("fmode").value);
$("fperson").onclick = () => { $("fperson").blur(); setFollow("person"); };
$("fstop").onclick = () => { $("fstop").blur(); setFollow("off"); };
function showFollow(f) {
  if (!f) return;
  if (document.activeElement !== $("fmode") && !askOpen) $("fmode").value = f.mode;
  if (f.back !== undefined && document.activeElement !== $("fback")) $("fback").checked = f.back;
  if (f.arm) { $("farm").value = f.arm; if (f.firm) $("ffirm").value = f.firm; }
  const what = { ready: "take the hand", tare: "hold it still", lead: "pull to lead" }[f.state] || f.why || "waiting";
  $("fmsg").textContent = f.mode === "off" ? (f.why_off && f.why_off !== "operator" ? "off: " + f.why_off : "") :
    f.mode === "person" ? (f.person ? `following: you are ${f.person[0]} m ahead, ${f.person[1]} m left` : "stand in front of the robot") :
    !f.ready ? (f.why || "waiting") : (f.prompt || what) +
    (f.person ? ` | lidar sees you ${f.person[0]} m ahead, ${f.person[1]} m left` : " | lidar does not see you");
}
const holdNow = () => holdBtn || keys.has("g");   // path (curvature): the G key is a second HOLD input, release = stop
function curvatureCmd() {
  const e = env(), c = Number($("cv").value) / 100;
  const v = holdNow() ? clampv(c * (c >= 0 ? e.vx_max : -e.vx_min), e.vx_min, e.vx_max) : 0;
  return { mode: "curvature", held: holdNow(), v, kappa: Number($("ck").value) / 100 };
}
// sim: the sliders scale the limits file's own maxima
function simVelocity() {
  const d = driveInput(), lim = simLim();
  return { active: d.src !== "none", vx: d.fx * lim[0] * scale(), vy: d.fy * lim[1] * scale(), wz: d.fw * lim[2] * tscale() };
}

// robot drive modes (Joystick, Path (curvature), Waypoints, ROS cmd_vel)
function setDriveMode(m) {
  mode = m;
  document.querySelectorAll("#modetabs button").forEach((o) => o.classList.toggle("on", o.dataset.mode === m));
  for (const p of ["teleop", "curvature", "waypoints", "ros"]) $("pane-" + p).hidden = p !== m;
  if (ROBOT) $("hold").hidden = m !== "curvature";
  holdUp(); pad = null;
}
document.querySelectorAll("#modetabs button").forEach((b) => { b.onclick = () => setDriveMode(b.dataset.mode); });

// =================================================================== heartbeat (the deadman)
let lastBeatT = 0, gapUntil = 0, lastOk = 0, otherClients = 0;
// robot: 10 Hz while this tab is visible; up to 3 in flight (one slow request must not leave a gap: 2026-12-02, 8+ deadman disarms on 0.30 s gaps)
let hbSeq = Date.now(), hbInFlight = 0, loopDown = false, needNeutral = false;
const runNow = () => !needNeutral;  // ros (tasks) and waypoints: no hold-to-run (operator 2026-12-14); "released" while the server asks for it
async function beatRobot() {
  drawPad();
  if (!token || hbInFlight >= 3 || document.visibilityState !== "visible") return;
  const nowP = performance.now(); if (lastBeatT > 0 && nowP - lastBeatT > 250) gapUntil = nowP + 4000; lastBeatT = nowP;
  const body = mode === "teleop" ? teleopCmd() : mode === "curvature" ? curvatureCmd() : { mode, held: runNow() };
  body.seq = ++hbSeq;               // monotonic per page: the server drops a reordered older frame (a late held=true never moves the robot)
  hbInFlight++;
  const r = await api("/api/heartbeat", body, 600);
  hbInFlight--;
  if (r.status === 503) loopDown = true;
  else if (r.ok) { loopDown = false; needNeutral = !!(r.j && r.j.need_neutral); }
  if (!r.ok && r.j && !String($("armmsg").className).includes("stop")) $("armmsg").textContent = r.j.error || "";
}
// sim: clocked by a worker (a background tab throttles the main thread's timers to 1 Hz); up to 2 in flight; the answer is the state feed
let busy = 0, beatSeq = 0, beatApplied = 0, lastMode = "ros";
async function beatSim() {
  drawPad();
  if (busy >= 2) return;
  const nowP = performance.now(); if (lastBeatT > 0 && nowP - lastBeatT > 250) gapUntil = nowP + 4000; lastBeatT = nowP;
  busy++;
  const my = ++beatSeq, v = simVelocity(), m = v.active ? "teleop" : mode;
  // the supervisor wants a released input after the input source changes (hold-to-run): the first beat of a new mode is never "held"
  const held = (holdBtn || v.active || $("latch").checked) && m === lastMode; lastMode = m;
  const r = await api("/api/heartbeat", { held, mode: m, vx: v.vx, vy: v.vy, wz: v.wz }, 900);
  busy--;
  if (r.ok && r.j && my > beatApplied) {
    beatApplied = my; lastOk = Date.now(); S = r.j; otherClients = r.j.clients || 0; renderSim();
    if (r.j.heartbeat_error) $("armmsg").textContent = "Heartbeat refused: " + r.j.heartbeat_error;
  }
  $("conn").classList.toggle("on", Date.now() - lastOk > 2500 && lastOk > 0);
}
// visible warnings: hidden tab, beat gaps over 250 ms, another page connected (sim), simulator notices
let noticeSeen = null, noticeUntil = 0, noticeText = "";
function updateWarn() {
  const w = [], nowP = performance.now();
  if (document.hidden) w.push(ROBOT ? "This tab is in the background: it sends no heartbeat and the robot stops (deadman)." : "This tab is in the background: the browser may slow its heartbeat and the robot stops. Keep it in front.");
  if (nowP < gapUntil) w.push("Heartbeat gaps over 250 ms (slow link or busy browser): the deadman may stop the robot.");
  if (otherClients > 1) w.push(otherClients + " pages are connected to this robot: close the others.");
  if (S && S.notice && S.notice.n !== undefined && S.notice.n !== noticeSeen) { noticeSeen = S.notice.n; noticeUntil = nowP + 15000; noticeText = S.notice.text; }
  if (nowP < noticeUntil) w.push(noticeText);
  const e = $("hbwarn"); e.textContent = w.join("  |  "); e.classList.toggle("on", w.length > 0);
}
document.addEventListener("visibilitychange", updateWarn);

// =================================================================== power: arm, disarm, reset, damp, controller, release vendor
$("arm").onclick = async () => {
  const m = $("armmsg"); m.className = "msg"; m.textContent = "arming...";
  const r = await API.arm();
  const ok = r.j && r.j.ok;
  m.className = ok ? "msg" : "msg bad";
  m.textContent = ok ? (ROBOT ? "ARMED: release every key once before driving" : "Armed. Hold the button (or W A S D) to move.") : "Not armed: " + reason(r);
};
$("disarm").onclick = async () => { await API.disarm(); $("armmsg").className = "msg"; $("armmsg").textContent = "Disarmed."; };
$("resetstop").onclick = async () => { const r = await api("/api/reset_stop", {}); $("armmsg").className = "msg"; $("armmsg").textContent = r.ok ? "STOP reset. Arm to run again." : "Reset refused: " + reason(r); };
$("reset").onclick = async () => {
  $("armmsg").className = "msg"; $("armmsg").textContent = "Resetting (about 5 s)…";
  const r = await api("/api/reset", {}, 35000);
  $("armmsg").textContent = r.j && r.j.ok ? "Robot reset and disarmed." : "Reset failed: " + reason(r);
  if (V && V.clearPath) V.clearPath();
};
$("damp").onclick = async () => {
  if (!(await ask("Damp: the robot goes limp and falls unless it is supported (gantry / rope). Send?"))) return;
  const r = await api("/api/damp", {});
  $("armmsg").textContent = r.j ? (r.j.result || r.j.error || "") : reason(r);
};
$("ctlsel").onchange = async () => { const r = await api("/api/controller", { name: $("ctlsel").value }); if (!r.ok) $("armmsg").textContent = reason(r); };
$("relbtn").onclick = async () => { const r = await api("/api/release_vendor", { text: $("reltext").value }); $("armmsg").textContent = r.j ? (r.j.reason || r.j.error || "") : reason(r); };
$("wpsend").onclick = async () => {
  const wps = $("wps").value.split("\n").map((l) => l.trim().split(/[\s,]+/).map(Number)).filter((a) => a.length >= 2 && a.every(isFinite));
  const r = await api("/api/waypoints", { waypoints: wps });
  $("armmsg").textContent = r.j ? (r.j.ok ? `${wps.length} waypoints sent` : reason(r)) : reason(r);
};
async function clearMemory(out) {
  if (!(await ask("Clear the obstacle memory? Only if you have SEEN that nothing is in front of, beside or behind the robot's feet."))) return;
  const r = await API.clearMemory(), ok = r.ok && r.j && r.j.ok !== false;
  out.textContent = ok ? "obstacle memory cleared" : "refused: " + reason(r); toast(out.textContent, 3000);
}
$("gateclear").onclick = () => clearMemory($("gatemsg"));
$("clrmem").onclick = () => clearMemory($("mapmsg"));

// A goal or a path in the simulator is a task, not driving: once accepted the robot arms (if needed) and runs on its own until the
// navigation ends. STOP, Esc and Space still stop it at once (stop() clears the latch).
let autoRun = null;
async function armForTask() {                  // "" when armed (arms if needed), else why not
  if (S && S.armed) return "";
  const r = await API.arm();
  return r.j && r.j.ok ? "" : reason(r);
}
function startAutoRun(text, track = true) {    // track: endAutoRun ends it with the navigation (the map route ends itself: track = false)
  $("armmsg").className = "msg"; $("armmsg").textContent = text + " STOP, Esc or Space stop it.";
  $("latch").checked = true; autoRun = track ? { t0: Date.now() } : null;
}
async function runToGoal() {
  const err = await armForTask();
  if (err) { $("armmsg").className = "msg bad"; $("armmsg").textContent = "Goal sent, but the robot is not armed: " + err + ". Fix that, then Arm."; return false; }
  startAutoRun("Running to the goal on its own.");
  return true;
}
function endAutoRun(s) {                       // the navigation has finished: back to hold-to-run
  if (!autoRun || Date.now() - autoRun.t0 < 2500) return;
  const st = s.nav && s.nav.state;
  if (["SUCCEEDED", "FAILED", "STOPPED", "IDLE", undefined, null].includes(st)) {
    $("latch").checked = false; autoRun = null;
    $("armmsg").className = "msg"; $("armmsg").textContent = st === "SUCCEEDED" ? "Arrived. Hold to drive again." : "Navigation ended (" + (st || "idle") + "). Hold to drive again.";
  }
}

// =================================================================== side panel tabs
let pane = "drive";
document.querySelectorAll(".tab").forEach((t) => { t.onclick = () => {
  pane = t.dataset.pane;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("on", p.id === "p-" + pane));
  if (S) renderSim();
}; });

// =================================================================== simulator state (the heartbeat's answer)
let S = null, plan = null;
function obstacleText(o) {
  if (!o || o.scale === null || o.scale === undefined) return "–";
  const d = o.distance === null || o.distance === undefined || !isFinite(o.distance) ? "clear" : o.distance.toFixed(2) + " m ahead";
  return o.scale < 1 ? `<b class="cw">${o.scale <= 0 ? "holding" : "slowed to " + Math.round(o.scale * 100) + " %"}</b> · ${esc(d)}` : esc(d);
}
function renderGate(g) {
  if (!g) return;
  const f = (v) => (v === null || v === undefined ? "–" : typeof v === "number" ? v.toFixed(2) : esc(String(v)));
  const mem = g.memory && Object.keys(g.memory).length ? Object.entries(g.memory).map(([k, v]) => `${k} ${Number(v).toFixed(2)} m`).join(", ") : "none";
  $("gatesrc").textContent = g.source + (g.floor_plane ? " · floor fit" : "");
  kv($("gatekv"), [
    ["Reason", `<b class="${g.scale !== null && g.scale < 1 ? "cw" : "cg"}">${esc(g.reason || "–")}</b>${g.hard ? " · HARD" : ""}${g.held ? " · held" : ""}`],
    ["Distance / cap", `<span class="num">${f(g.distance)} m / ${f(g.cap)} m</span>`],
    ["Scale (1 = free)", `<span class="num">${f(g.scale)}</span>${g.d_stop ? ` · stop at ${f(g.d_stop)} m` : ""}`],
    ["Direction", g.direction === -1 ? "backwards" : g.direction === 1 ? "forwards" : "–"],
    ["Memory", esc(mem)], ["Warning", g.warning ? `<span class="cw">${esc(g.warning)}</span>` : "–"],
    ["Source status", g.guard && g.guard.reason ? esc(String(g.guard.reason)) : "–"],
  ]);
}
function renderSim() {
  const s = S; if (!s || !s.ready) return;
  endAutoRun(s);
  chip("c-arm", s.fault ? "FAULT " + s.fault : s.armed ? (s.held ? "Armed · running" : "Armed · hold to run") : s.stop_latched ? "Stopped" : "Disarmed",
       s.fault ? "bad" : s.armed ? (s.held ? "ok" : "warn") : "");
  chip("c-link", "link ok", "ok");
  const lv = s.safety.level;
  chip("c-safe", "Safety " + lv + (s.safety.reasons.length ? " · " + s.safety.reasons.join(", ") : ""), lv === "ok" ? "ok" : lv === "slow" ? "warn" : "bad");
  const t = s.task;
  chip("c-task", t.state === "idle" ? "Idle" : (t.command || "Task") + " · " + t.state + (t.message ? " · " + t.message : ""),
       t.state === "running" ? "warn" : t.state === "succeeded" ? "ok" : t.state === "failed" ? "bad" : "");
  const p = s.pose;
  chip("c-pose", p ? `${p.x.toFixed(2)}, ${p.y.toFixed(2)} m · ${(p.yaw * 57.3).toFixed(0)}°` + (p.healthy ? "" : " · LOST") : "no pose", p && p.healthy ? "ok" : "bad");
  chip("c-rtf", `t ${s.t.toFixed(0)} s · ×${s.rtf.toFixed(2)}`, s.rtf < 0.7 ? "warn" : "");
  const tr = s.truth, err = p ? Math.hypot(p.x - tr.x, p.y - tr.y) : null;
  kv($("robotkv"), [
    ["Posture", tr.fallen ? "<b class='cb'>FALLEN</b>" : `upright · tilt ${tr.tilt_deg}°`],
    ["Speed command", `<span class="num">${s.cmd.map((v) => v.toFixed(2)).join(" / ")}</span>`],
    ["Supervisor", esc(s.supervisor)],
    ["Navigation", esc(s.nav.state || "–")],
    ["Obstacle stage", obstacleText(s.obstacle)],
    ["Pose error", err === null ? "–" : `<span class="num">${(err * 100).toFixed(1)} cm</span>`],
    ["Controller", s.deploy.running ? "running" : "<b class='cb'>stopped</b>"],
    ["Motors", s.motors_passive ? "<b class='cb'>passive</b>" : "active"],
  ]);
  $("warn").textContent = [s.teleop_guard, s.autonomy_error].filter(Boolean).join(" · ");
  renderGate(s.stage); renderSliders();
  kv($("standins"), [
    ["Physics", "Isaac Sim 6, PhysX"], ["Robot software", "the onboard stack, unchanged"],
    ["Locomotion", "stand-in policy (AGILE)"], ["Pose", "simulator truth + noise"],
    ["Detector", esc(s.detector.name) + (s.detector.ms ? ` · ${s.detector.ms} ms` : "")], ["Language", "grammar · Jev is a fake"],
    ["Lidar", plan && plan.lidar ? "simulated" : "off (Isaac 6 port pending)"],
    ["Grasp", s.grasp_assist ? `<b class='cb'>${esc(s.grasp_assist.note)}</b>${s.grasp_assist.glued ? " · glued: " + esc(s.grasp_assist.glued) : ""}` : "simulated fingers only"],
  ]);
  $("detname").textContent = s.detector.name;
  $("parsersrc").textContent = s.parser.mode === "grammar" ? "" : `Last sentence understood by ${s.parser.source}${s.parser.error ? " (" + s.parser.error + ")" : ""} · Jev calls ${s.parser.jev_calls}`;
  if (s.parser.mode !== $("parser").value && document.activeElement !== $("parser")) $("parser").value = s.parser.mode;
  if (s.task.state === "running" && s.armed && !s.held) $("armmsg").textContent = "A task is running: hold the button to let the robot move.";
  document.querySelectorAll("#faults [data-k]").forEach((b) => { const on = !!(s.faults && s.faults[b.dataset.k]); b.dataset.on = on ? "1" : "0"; b.textContent = on ? "On" : "Off"; b.className = "btn small" + (on ? " on" : ""); });
  renderDoors(s.doors || []);
  if (pane === "see") renderSee(s);
}

// faults (Tests tab, simulator)
const FAULTS = [["depth_dropout", "Depth dropout", "the D435 delivers no depth"], ["stale_frames", "Stale camera", "the D435 stops updating"],
  ["localizer_lost", "Pose lost", "the localizer reports unhealthy"], ["lowstate_lost", "State link lost", "rt/lowstate stops"],
  ["controller_exit", "Controller exits", "the locomotion process dies"]];
FAULTS.forEach(([k, l, d]) => {
  const row = document.createElement("div"); row.className = "door";
  row.innerHTML = `<div class="meta"><b>${l}</b><div>${d}</div></div>`;
  const b = document.createElement("button"); b.className = "btn small"; b.textContent = "Off"; b.dataset.on = "0"; b.dataset.k = k;
  b.onclick = async () => { const on = b.dataset.on === "0"; const r = await api("/api/fault", { name: k, on });
    if (r.j && r.j.ok) { toast(l + (on ? " on" : " off")); if (r.j.note) toast(r.j.note, 5000); } else toast("Failed: " + reason(r)); };
  row.appendChild(b); $("faults").appendChild(row);
});

// doors (World tab; also clickable in the 3D view)
let doorRows = "";
function renderDoors(doors) {
  const key = doors.map((d) => d.id + ":" + d.angle_deg + ":" + d.moving).join("|"); if (key === doorRows) return; doorRows = key;
  $("doorlist").innerHTML = "";
  for (const d of doors) {
    const open = Math.abs(d.angle_deg || 0) > 8;
    const row = document.createElement("div"); row.className = "door";
    row.innerHTML = `<div class="meta"><b>Door ${esc(d.id.replace("obj_", "#"))}</b><div class="num">${d.angle_deg === null ? "angle unknown" : open ? Math.abs(d.angle_deg).toFixed(0) + "° open" : "closed"}${d.moving ? " · moving" : ""}</div></div>`;
    const b = document.createElement("button"); b.className = "btn small"; b.textContent = open ? "Close" : "Open";
    b.onclick = () => toggleDoor(d.id, !open); row.appendChild(b); $("doorlist").appendChild(row);
  }
}
async function toggleDoor(id, open) {
  const r = await api("/api/door", { door: id, open });
  toast(r.j && r.j.ok ? `${open ? "Opening" : "Closing"} door ${id.replace("obj_", "#")}` : "Door: " + reason(r));
}
function renderSee(s) {
  const d = s.detections || {};
  $("detlist").textContent = "Detected: " + ((d.d435 || []).map((x) => `${x.label} ${Math.round(x.confidence * 100)}%`).join(", ") || "nothing");
  const rows = s.scene.map((o) => `<tr><td>${esc(o.label)}</td><td>${esc(o.color)}</td><td class="num">${esc(o.range_m)} m</td><td class="num">${esc(o.x)}, ${esc(o.y)}, ${esc(o.z)}</td></tr>`).join("");
  $("scenelist").innerHTML = rows ? `<table><tr><th>Object</th><th>Colour</th><th>Range</th><th>Body x, y, z</th></tr>${rows}</table>` : "No objects in memory.";
}

// =================================================================== robot status (GET /api/status, 4 Hz)
let status = null, lastStatusOk = 0;
function renderRobot(s) {
  const sup = s.supervisor, armed = sup.state === "armed";
  const noLoop = loopDown || s.loop_hz < (s.loop_hz_min || 40) || (s.loop_age_ms !== null && s.loop_age_ms > 200);
  chip("c-arm", noLoop ? "NO CONTROL LOOP" : s.fault ? "FAULT: " + s.fault : armed ? (needNeutral ? "ARMED: release input" : sup.held ? "ARMED: MOVING" : "ARMED") : sup.stop_latched ? "STOP LATCHED" : "DISARMED",
       noLoop || s.fault ? "bad" : armed ? "armed" : sup.stop_latched ? "bad" : "");
  chip("c-ctl", "controller " + s.controller, s.controller_status && s.controller_status.fault ? "bad" : "");
  chip("c-loop", `loop ${fmt(s.loop_hz, 0)} Hz · state ${s.state_age_ms === null ? "none" : fmt(s.state_age_ms, 0) + " ms"}`, noLoop ? "bad" : s.state_age_ms === null || s.state_age_ms > 100 ? "warn" : "ok");
  chip("c-hb", `heartbeat ${fmt(sup.heartbeat_hz, 0)} Hz`, armed && sup.heartbeat_hz < 8 ? "warn" : "");
  { const c = s.cmd || [0, 0, 0]; chip("c-cmd", "sending " + fmt(c[0], 2) + " m/s, " + fmt(c[1], 2) + " side, " + fmt(c[2], 2) + " rad/s" + (Math.hypot(c[0], c[1]) > 0.01 && Math.hypot(c[0], c[1]) < MIN_WALK ? " (below 0.3: idle)" : "")); }
  renderSliders();
  const sel = $("ctlsel");
  if (sel.options.length !== s.controllers.length) {
    sel.innerHTML = "";
    for (const n of s.controllers) { const o = document.createElement("option"); o.value = o.textContent = n; sel.appendChild(o); }
  }
  if (document.activeElement !== sel) sel.value = s.controller;
  sel.disabled = armed; $("arm").disabled = armed || sup.stop_latched; $("disarm").disabled = !armed;
  $("resetstop").disabled = !sup.stop_latched && !(s.controller_status && s.controller_status.fault);
  $("standmsg").textContent = s.stand_message || "";
  const pf = $("preflight"); pf.innerHTML = "";
  for (const c of s.preflight) {
    const e = li("", c.status); const sp = document.createElement("span"); sp.className = "s"; sp.textContent = c.status.toUpperCase();
    e.appendChild(sp); e.appendChild(document.createTextNode(c.name + ": " + c.detail));
    if (!c.required) { const a = document.createElement("span"); a.className = "adv"; a.textContent = " (advisory)"; e.appendChild(a); }
    pf.appendChild(e);
  }
  $("pfsum").textContent = s.preflight_green ? "GREEN" : "NOT GREEN: arming refused";
  $("pfsum").className = s.preflight_green ? "ok" : "fail";
  const L = s.limits;
  $("envelope").textContent = `vx ${L.vx_min}..${L.vx_max} m/s, vy +-${L.vy_max} m/s, wz +-${L.wz_max} rad/s, ramp ${L.ax}/${L.ay}/${L.awz}, deadman ${L.deadman_timeout_s} s`;
  kv($("robotkv"), [
    ["Tilt", s.tilt_deg === null || s.tilt_deg === undefined ? "–" : `<span class="num">${fmt(s.tilt_deg, 1)}°</span>`],
    ["Mode / owner", esc(`${s.mode || "–"} / ${s.owner || "–"}`)],
    ["Controller", s.controller_status && s.controller_status.fault ? `<b class="cb">${esc(s.controller_status.fault)}</b>` : esc(s.controller)],
    ["Obstacle stage", s.obstacle ? obstacleText(s.obstacle) : "–"],
    ["Navigation", esc(s.nav ? (s.nav.state || "loaded") : "no module")],
    ["Battery", "UNKNOWN (not in rt/lowstate)"],
  ]);
  $("warn").textContent = [s.fault_detail, s.obstacle && s.obstacle.warning].filter(Boolean).join(" · ");
  $("robot").textContent = JSON.stringify({ tilt_deg: s.tilt_deg, imu: s.imu, meta: s.meta, controller: s.controller_status,
    shadow: s.shadow, owner: s.owner, mode: s.mode, run_dir: s.run_dir, battery: "UNKNOWN (not in rt/lowstate)" }, null, 1);
  $("lowcmd").hidden = !(s.lowcmd && s.lowcmd.enabled);
  $("navinfo").textContent = s.nav ? JSON.stringify(s.nav) : "No navigation module loaded (config nav_module): waypoints disabled.";
  $("wpsend").disabled = !s.nav;
  const ev = $("events"); ev.innerHTML = "";
  for (const e of s.events.slice().reverse()) {
    const t = e.event === "transition" ? `${fmt(e.t, 2)} ${e.from} -> ${e.to} (${e.reason}${e.detail ? ": " + e.detail : ""})` : `${fmt(e.t, 2)} ${e.event} ${JSON.stringify(Object.fromEntries(Object.entries(e).filter(([k]) => !["t", "event"].includes(k))))}`;
    ev.appendChild(li(t));
  }
  renderRobotCams(s.cameras || []);
  if (M && M.statusChanged) M.statusChanged(s);
}
async function pollStatus() {
  if (token) {
    const r = await api("/api/status", undefined, 2000);
    if (r.ok && r.j) { status = r.j; lastStatusOk = Date.now(); renderRobot(status); }
  }
  const lost = Date.now() - lastStatusOk > 1000;
  chip("c-link", lost ? "link LOST" : "link ok", lost ? "bad" : "ok");
  if (lost) chip("c-arm", "NO LINK", "bad");
  $("conn").classList.toggle("on", lost && lastStatusOk > 0 && Date.now() - lastStatusOk > 2500);
}

// plots (robot, 60 s)
let rows = [], since = 0;
function plot(cv, series) {
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  if (rows.length < 2) return;
  const t1 = rows[rows.length - 1].wall, t0 = t1 - 60;
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (const r of rows) { const v = r[s.k]; if (v !== null && v !== undefined) { const y = v * (s.f || 1); lo = Math.min(lo, y); hi = Math.max(hi, y); } }
  if (!isFinite(lo)) return;
  if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
  const pd = (hi - lo) * 0.1; lo -= pd; hi += pd;
  const X = (t) => ((t - t0) / 60) * w, Y = (v) => h - ((v - lo) / (hi - lo)) * h;
  ctx.strokeStyle = "#2c333b"; ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(w, Y(0)); ctx.stroke();
  ctx.fillStyle = "#9aa3ad"; ctx.font = "11px sans-serif"; ctx.fillText(hi.toFixed(2), 2, 11); ctx.fillText(lo.toFixed(2), 2, h - 3);
  for (const r of rows) if (r.armed) { ctx.fillStyle = "rgba(224,72,62,0.08)"; ctx.fillRect(X(r.wall), 0, w / 600 + 1, h); }
  for (const s of series) {
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue(s.c); ctx.beginPath();
    let pen = false;
    for (const r of rows) { const v = r[s.k]; if (v === null || v === undefined) { pen = false; continue; } const x = X(r.wall), y = Y(v * (s.f || 1)); if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y); pen = true; }
    ctx.stroke();
  }
}
async function pollPlots() {
  if (!token) return;
  const r = await api("/api/plots?since=" + since);
  if (r.ok && Array.isArray(r.j) && r.j.length) { rows = rows.concat(r.j); since = rows[rows.length - 1].wall; const cut = since - 60; rows = rows.filter((x) => x.wall >= cut); }
  if (pane !== "system") return;
  plot($("plotv"), [{ k: "vx_target", c: "--c1" }, { k: "vx", c: "--c2" }, { k: "wz", c: "--c3" }, { k: "gyro_z", c: "--c4" }]);
  plot($("plots"), [{ k: "state_age_ms", c: "--c5" }, { k: "tilt_deg", c: "--c6" }, { k: "loop_hz", c: "--c7", f: 0.1 }]);
}
// logs (robot): download links carry the token as ?token= (GET only)
async function pollLogs() {
  if (!token) return;
  const r = await api("/api/logs"); if (!r.ok || !Array.isArray(r.j)) return;
  const ul = $("logs"); ul.innerHTML = "";
  for (const f of r.j) {
    const e = document.createElement("li"), a = document.createElement("a");
    a.href = `/api/logs/${encodeURIComponent(f.name)}?token=${encodeURIComponent(token)}`; a.textContent = `${f.name} (${(f.bytes / 1024).toFixed(0)} kB)`;
    a.download = f.name; e.appendChild(a); ul.appendChild(e);
  }
}
// resources (robot computer)
async function pollRes() {
  if (!token || document.visibilityState !== "visible" || !has("resources")) return;
  const r = await api("/api/resources", undefined, 1500);
  if (!r.ok || !r.j || r.j.pending) return;
  const d = r.j, t = d.temps_c || {}, hot = Math.max(0, ...Object.values(t)), bars = $("cpubars");
  while (bars.children.length < d.cpu_pct.length) { const c = document.createElement("div"); c.appendChild(document.createElement("i")); bars.appendChild(c); }
  d.cpu_pct.forEach((v, i) => { bars.children[i].firstChild.style.height = Math.min(100, v) + "%"; bars.children[i].title = `core ${i}: ${v}%`; });
  const lines = [
    `CPU  ${d.cpu_mhz}/${d.cpu_max_mhz} MHz   load ${d.load_avg.join(" ")}   clocks ${d.clocks_locked ? "LOCKED" : "NOT LOCKED"}`,
    `GPU  ${d.gpu.load_pct === null ? "n/a" : d.gpu.load_pct + " %"}${d.gpu.freq_mhz ? " @ " + d.gpu.freq_mhz + " MHz" : ""}`,
    `RAM  ${(d.mem.used_mb / 1024).toFixed(1)} / ${(d.mem.total_mb / 1024).toFixed(1)} GB   swap ${d.mem.swap_used_mb} MB   disk free ${d.disk_free_gb} GB`,
    `temp ${Object.entries(t).filter(([k]) => /cpu|gpu|tj/.test(k)).map(([k, v]) => k.replace("-thermal", "") + " " + v).join("  ")}`,
    "", "pid      cpu%   rss MB  process"];
  for (const p of d.procs) lines.push(`${String(p.pid).padEnd(8)} ${String(p.cpu_pct).padEnd(6)} ${String(p.rss_mb).padEnd(7)} ${p.cmd}`);
  $("resbox").textContent = lines.join("\n");
  const warn = [];
  if (!d.clocks_locked) warn.push("CPU clocks are not locked: run `sudo jetson_clocks` for real-time control.");
  if (hot > 80) warn.push(`hot: ${hot} C`);
  if (d.mem.total_mb && d.mem.used_mb / d.mem.total_mb > 0.9) warn.push("RAM above 90 %");
  $("resnote").textContent = warn.join("  ");
}

// walking settings (robot: SONIC mode, click-to-go speeds)
let walkEditing = false, walkModes = [];
function showWalk(w) {
  const sel = $("wmode");
  walkModes = w.modes;
  if (!sel.options.length) {
    for (const g of [...new Set(w.modes.map((m) => m.group))]) {
      const og = document.createElement("optgroup"); og.label = g;
      for (const m of w.modes.filter((x) => x.group === g)) {
        const o = document.createElement("option"); o.value = m.id; o.disabled = !m.usable;
        o.textContent = m.name + (m.usable ? "" : ` (needs ${m.min} m/s)`); og.appendChild(o);
      }
      sel.appendChild(og);
    }
  }
  if (w.mode !== null) sel.value = String(w.mode);
  const cur = w.modes.find((m) => m.id === w.mode);
  $("wwarn").textContent = cur ? cur.warn : "";
  $("wheightrow").hidden = !(cur && cur.height);
  if (cur && cur.height) { $("wheight").min = cur.height[0]; $("wheight").max = cur.height[1]; $("wheight").value = w.height; $("wheightval").textContent = Number(w.height).toFixed(2) + " m"; }
  for (const [id, v, lo, hi, unit] of [["wspeed", w.speed, w.speed_min, w.speed_max, "m/s"], ["wturn", w.turn, w.turn_min, w.turn_max, "rad/s"]]) {
    $(id).min = lo; $(id).max = hi; $(id).value = v; $(id + "val").textContent = `${Number(v).toFixed(2)} ${unit} (max ${Number(hi).toFixed(2)})`;
  }
  $("wfloor").checked = w.walk_floor;
  $("wnormal").checked = !!w.normal_walk;
  showFollow(w.follow);
  $("wpushrow").hidden = w.push_stop === null || w.push_stop === undefined;
  $("wpush").checked = !!w.push_stop;
  $("wsteady").checked = !!w.steady_arms;
  $("wnoslow").checked = !!w.no_slow_stop;
  $("wswing").checked = !!w.finish_swing;
  $("wcalm").checked = !!w.message_hold;
  $("wfreshrow").hidden = w.forget_stale === null || w.forget_stale === undefined;
  $("wfresh").checked = !!w.forget_stale;
  $("wforgetrow").hidden = w.forget_people == null;
  $("wforget").checked = !!w.forget_people;
  $("wdepthrow").hidden = !w.depth;
  $("wdepth").checked = !!(w.depth && w.depth.wanted);
  $("wdepthmsg").textContent = !w.depth || w.depth.state === "on" ? "" :
    w.depth.state === "released" ? "camera free for others: LOW OBJECTS NEAR THE FEET ARE NOT SEEN" : w.depth.state;
  sel.disabled = !w.armed;
  sel.title = w.armed ? "" : "arm first: arming goes back to slow walk";
  const s = w.sending;
  $("wnow").textContent = s ? `Now sending: ${s.mode === 0 ? "idle" : (w.modes.find((m) => m.id === s.mode) || {}).name + (s.speed > 0 ? " " + s.speed + " m/s" : "")}.` : "";
}
async function pollWalk() {
  if (!token || walkEditing || document.visibilityState !== "visible" || document.activeElement === $("wmode") || askOpen) return;
  const r = await api("/api/walk", undefined, 1500); if (r.ok && r.j && !walkEditing) showWalk(r.j);
}
async function setWalk(body) {
  const nav = !("mode" in body || "height" in body || "push_stop" in body || "steady_arms" in body || "depth" in body || "forget_people" in body || "forget_stale" in body || "message_hold" in body || "no_slow_stop" in body || "finish_swing" in body || Object.keys(body).some((k) => k.startsWith("follow_"))), out = $(nav ? "navmsg" : "wmsg");
  const r = await api("/api/walk", body, 3000);
  out.textContent = r.status === 0 ? "no answer" : r.ok ? (nav ? "saved for the next goal" : "mode set") : "refused: " + reason(r);
  if (r.ok && r.j) showWalk(r.j);
  walkEditing = false;
}
for (const id of ["wspeed", "wturn"]) {
  $(id).oninput = () => { walkEditing = true; $(id + "val").textContent = Number($(id).value).toFixed(2); };
  $(id).onchange = () => setWalk({ [id === "wspeed" ? "speed" : "turn"]: Number($(id).value) });
}
$("wmode").onchange = async () => {
  const m = walkModes.find((x) => x.id === Number($("wmode").value));
  if (!m) return;
  if (!m.confirm) { setWalk({ mode: m.id }); return; }
  walkEditing = true;
  const typed = await ask(`${m.name.toUpperCase()}: NEVER RUN ON THIS ROBOT.\n${m.warn}\n${m.id === 2 ? "Forward limit rises to 1.0 m/s; set the speed slider to 80% or more. The guard stops it about 1.6 m short.\n" : ""}Robot on the rope, remote in hand.`, m.confirm);
  if (typed === m.confirm) setWalk({ mode: m.id, confirm: typed }); else { walkEditing = false; $("wmsg").textContent = "mode not changed"; $("wmode").blur(); }
};
$("wheight").oninput = () => { walkEditing = true; $("wheightval").textContent = Number($("wheight").value).toFixed(2) + " m"; };
$("wheight").onchange = () => setWalk({ height: Number($("wheight").value) });
$("wfloor").onchange = () => setWalk({ walk_floor: $("wfloor").checked });
$("wpush").onchange = () => setWalk({ push_stop: $("wpush").checked });
$("wnoslow").onchange = () => setWalk({ no_slow_stop: $("wnoslow").checked });
$("wswing").onchange = () => setWalk({ finish_swing: $("wswing").checked });
$("wcalm").onchange = () => setWalk({ message_hold: $("wcalm").checked });
$("wfresh").onchange = () => setWalk({ forget_stale: $("wfresh").checked });
$("wforget").onchange = () => setWalk({ forget_people: $("wforget").checked });
$("wdepth").onchange = () => setWalk({ depth: $("wdepth").checked });
$("wsteady").onchange = () => setWalk({ steady_arms: $("wsteady").checked });
$("wnormal").onchange = () => setWalk({ normal_walk: $("wnormal").checked });

// =================================================================== cameras: See tab and the picture-in-picture
const SIM_PIP = [["d435_rgb", "D435 colour · looks 48° down"], ["head_rgb", "Head camera colour"], ["d435_depth", "D435 depth"], ["d435_sem", "D435 detections"]];
let pipI = 0;
const pipList = () => (ROBOT ? ((status && status.cameras) || []).map((n) => [n, n]) : SIM_PIP);
$("pip-cycle").onclick = () => { const l = pipList(); if (!l.length) return; pipI = (pipI + 1) % l.length; $("pip-name").textContent = l[pipI][1]; };
const inflight = {}, lastFrame = {};
async function pullImage(name, img) {
  if (!img || inflight[img.id]) return; inflight[img.id] = true;
  const ac = new AbortController(), t = setTimeout(() => ac.abort(), 3000);
  try {
    const r = await fetch(API.camera(name), { headers: { "Authorization": "Bearer " + token, "X-Client": clientId }, cache: "no-store", signal: ac.signal });
    if (r.ok) {
      const f = r.headers.get("X-Frame");
      if (f === null || f !== lastFrame[img.id]) { lastFrame[img.id] = f; const u = URL.createObjectURL(await r.blob()), old = img.src; img.src = u; if (old.startsWith("blob:")) URL.revokeObjectURL(old); }
    }
  } catch (e) { /* next tick */ } finally { clearTimeout(t); inflight[img.id] = false; }
}
function renderRobotCams(names) {
  const box = $("cams");
  for (const n of names) {
    if (document.getElementById("cam-" + n)) continue;
    const d = document.createElement("div"); d.className = "cam";
    const im = document.createElement("img"); im.id = "cam-" + n; im.alt = n;
    const cap = document.createElement("div"); cap.className = "cap"; cap.textContent = n;
    d.append(im, cap); box.appendChild(d);
  }
  $("nocams").textContent = names.length ? "" : "No camera on this run (serve --camera realsense / fake).";
  $("pip").classList.toggle("empty", !names.length);
  if (names.length && $("pip-name").textContent === "camera") $("pip-name").textContent = names[0];
}
function pullCameras() {
  if (!token || document.visibilityState !== "visible") return;
  const l = pipList();
  if (l.length) { pipI %= l.length; pullImage(l[pipI][0], $("pip-img")); }
  if (pane !== "see") return;
  if (ROBOT) for (const [n] of l) pullImage(n, document.getElementById("cam-" + n));
  else for (const n of ["d435_rgb", "d435_depth", "head_rgb", "head_depth", "d435_sem"]) pullImage(n, $("i-" + n));
}

// =================================================================== Tell: sentences (sim: the command gateway; robot: the task stack)
function bubble(html, cls) { const d = document.createElement("div"); d.className = "bubble " + (cls || ""); d.innerHTML = html; $("log").appendChild(d); d.scrollIntoView({ block: "nearest" }); return d; }
function confirmBtns(d, onOk, onNo) {
  const row = document.createElement("div"); row.className = "row";
  const ok = document.createElement("button"); ok.textContent = "Confirm"; ok.className = "btn small primary";
  const no = document.createElement("button"); no.textContent = "Cancel"; no.className = "btn small"; row.append(ok, no); d.appendChild(row);
  ok.onclick = () => { row.remove(); onOk(); };
  no.onclick = () => { row.remove(); onNo(); };
}
async function sendSentence(text) {
  const t = (text !== undefined ? text : $("sentence").value).trim(); if (!t) return;
  $("sentence").value = ""; $("sentence").blur();                 // Space must reach STOP, not the text box
  bubble(esc(t), "me");
  if (ROBOT) { say(t); return; }
  const r = await api("/gw/api/command", { text: t }, 8000), j = r.j;
  if (!r.ok || !j) { bubble(r.status === 0 ? "No answer from the simulator." : "Refused (" + r.status + "): " + esc((j && j.detail) || ""), "err"); return; }
  if (!j.accepted) { bubble("Not understood: " + esc(j.reason), "err"); return; }
  if (j.executed) { bubble(j.answer ? "Status: <code>" + esc(JSON.stringify(j.answer.task || j.answer)) + "</code>" : "Done."); return; }
  confirmBtns(bubble("Understood: <code>" + esc(JSON.stringify(j.command)) + "</code>"), async () => {
    mode = "ros"; const c = await api("/gw/api/confirm", { id: j.id }); const s = c.j && c.j.status;
    bubble(s ? `Started: ${esc(s.state)}${s.message ? " · " + esc(s.message) : ""}` + (s.state === "running" ? " · hold to run" : "") : "Could not start: " + esc(reason(c)), s && s.state !== "failed" ? "" : "err");
  }, async () => { await api("/gw/api/cancel", {}); bubble("Cancelled."); });
}
// robot: POST /api/say. Moving tasks answer with a confirmation text first; a confirmed task runs in the ROS mode without hold-to-run
let taskWatch = false;
const taskLine = (j) => (j.ok ? `${j.state || ""} ${j.phase || ""} ${j.message || ""}`.trim() : j.reason || "refused");
async function say(text, accept) {
  const r = await api("/api/say", accept ? { text, accept: true } : { text }, 8000), j = r.j;
  if (!j) { bubble("No answer: " + esc(reason(r)), "err"); return; }
  if (j.confirm) {
    confirmBtns(bubble(esc(j.confirm)), async () => {
      if (mode !== "ros") { setDriveMode("ros"); await sleep(400); }      // a task runs in the ROS mode only
      say(text, true);
    }, () => bubble("Not started."));
    return;
  }
  bubble(esc(taskLine(j)) || "Done.", j.ok ? "" : "err");
  $("taskmsg").textContent = taskLine(j); taskWatch = true;
}
async function pollTask() {
  if (!taskWatch || !token) return;
  const r = await api("/api/say", {}, 1500); if (!r.j) return;
  if (r.j.state === "running") $("taskmsg").textContent = taskLine(r.j);
  else { $("taskmsg").textContent = taskLine(r.j); taskWatch = false; }
}
$("send").onclick = () => sendSentence();
$("sentence").addEventListener("keydown", (e) => { if (e.key === "Enter") sendSentence(); });
$("parser").onchange = async () => { const r = await api("/api/parser", { mode: $("parser").value }); if (!(r.j && r.j.ok)) toast("Failed: " + reason(r)); };
function initTell() {
  const chips = ROBOT ? [["What do you see?", "what do you see"], ["Bring me the cup", "bring me the cup"], ["Release", "release"], ["Stop task", "stop"], ["Arms down", "arms down"]]
    : [["go forward 1 meters"], ["turn left 90 degrees"], ["go to the cup"], ["status"], ["stop"]];
  for (const [label, text] of chips) {
    const b = document.createElement("button"); b.textContent = label; b.onclick = () => sendSentence(text || label); $("chips").appendChild(b);
  }
  $("sentence").placeholder = ROBOT ? "bring me the cup" : "go forward 1 meters";
  $("tellhint").textContent = ROBOT ? "Needs G1_FETCH=1. No hold-to-run: a confirmed task moves until it ends. STOP / Space / Esc stops it."
    : "The grammar understands move, turn, pick, place, stop and status. Every command waits for Confirm, then needs HOLD to move.";
}

// =================================================================== behaviour supervisor (docs/behaviour_chain.md section 4)
let BH = null, clearAt = 0, autoBusy = false;
const BH_CLASS = { SONIC: "ok", GETUP: "warn", HANDOVER: "warn", POLICY_HOLD: "warn", STOPPED: "warn", FALL_REFLEX: "bad", FAULT: "bad", DAMP: "bad" };
async function pollBehaviour() {
  if (!token || !has("behaviour")) return;
  const r = await API.behaviour("status");
  BH = r.j && typeof r.j === "object" && "available" in r.j ? r.j : { available: false, error: r.status === 0 ? "no answer from this server" : "HTTP " + r.status };
  renderBehaviour(BH);
}
const pollBehaviourNow = single(pollBehaviour);
function renderBehaviour(b) {
  const up = !!b.available;
  if (clearAt && Date.now() - clearAt > 15000) { $("bh-clear").checked = false; clearAt = 0; }
  $("bh-down").hidden = up;
  $("bh-down").textContent = up ? "" : `No behaviour supervisor answers (${b.error || "unknown"}). Get up, the supervisor's Damp and auto get-up are unavailable; STOP and everything else on this page work as before.`;
  $("bh-src").textContent = b.endpoint || (CAPS && CAPS.behaviour_endpoint) || "";
  const ss = supStop && Date.now() - supStop.at < 20000 ? supStop : null;        // a STOP's forward result stays in the chip for 20 s
  chip("c-beh", (up ? `${b.state}${b.sub_mode ? " · " + b.sub_mode : ""}` : "no supervisor") + (ss ? " · " + ss.text : ""), ss ? ss.cls : up ? BH_CLASS[b.state] || "" : "");
  const so = b.sonic || {};
  kv($("bh-kv"), up ? [
    ["State", `<b class="${{ ok: "cg", warn: "cw", bad: "cb" }[BH_CLASS[b.state]] || ""}">${esc(b.state)}</b>`],
    ["Sub-mode", esc(b.sub_mode || "–")],
    ["Pose", esc(b.pose || "–")],
    ["Plan", esc(b.plan || "–") + (b.plan_progress === null || b.plan_progress === undefined ? "" : ` · <span class="num">${Math.round(b.plan_progress * 100)} %</span>`)],
    ["Fall guard", `<span class="${b.fall_guard === "falling" ? "cb" : b.fall_guard === "armed" ? "cg" : ""}">${esc(b.fall_guard || "–")}</span>`],
    ["SONIC", so.running ? `running · pid ${esc(so.pid)} · gate ${esc(so.gate || "–")}` : `not running${so.gate ? " · gate " + esc(so.gate) : ""}`],
    ["Auto get-up", b.auto_getup ? "<b class='cw'>on</b>" : "off"],
    ["Last event", esc(b.last_event || "–")],
    ["Faults", b.faults && b.faults.length ? `<span class="cb">${esc(b.faults.join(", "))}</span>` : "none"],
  ] : [["Endpoint", esc(b.endpoint || (CAPS && CAPS.behaviour_endpoint) || "–")], ["Last STOP to it", b.last_stop ? esc(b.last_stop.result + (b.last_stop.reply && b.last_stop.reply.error ? ": " + b.last_stop.reply.error : "")) : "–"]]);
  $("bh-prog").style.width = up && typeof b.plan_progress === "number" ? clampv(b.plan_progress, 0, 1) * 100 + "%" : "0";
  $("bh-getup").disabled = !(up && $("bh-clear").checked && ["LYING", "SETTLE"].includes(b.state));
  $("bh-getup").title = !up ? "no supervisor" : !["LYING", "SETTLE"].includes(b.state) ? `only from LYING or SETTLE (now ${b.state})` : !$("bh-clear").checked ? "confirm first that the area is clear (2 m)" : "start the get-up plan";
  const held = up && b.state === "POLICY_HOLD" && so.running && b.sub_mode !== null && b.sub_mode !== undefined;   // held by SONIC
  $("bh-resume").disabled = !held;
  $("bh-resume").title = held ? "forward the runtime's commands to SONIC again" : "only in POLICY_HOLD under SONIC (after a Stop)";
  $("bh-damp").disabled = !up; $("bh-auto").disabled = !up || autoBusy;
  if (up && !autoBusy && document.activeElement !== $("bh-auto")) $("bh-auto").checked = !!b.auto_getup;
  const ul = $("bh-events"); ul.innerHTML = "";
  for (const [t, s] of (up && b.events ? b.events.slice().reverse() : [])) ul.appendChild(li(`${new Date(t * 1000).toLocaleTimeString()} ${s}`));
  if (up && !(b.events && b.events.length)) ul.appendChild(li("no events yet"));
}
$("bh-clear").onchange = () => { clearAt = $("bh-clear").checked ? Date.now() : 0; if (BH) renderBehaviour(BH); };
$("bh-getup").onclick = async () => {
  const m = $("bh-msg");
  if (!$("bh-clear").checked) { m.className = "msg bad"; m.textContent = "Confirm first that the area is clear (2 m)."; return; }
  $("bh-clear").checked = false; clearAt = 0;                       // one confirmation, one get-up
  const r = await API.behaviour("getup", { confirm_clear: true });
  m.className = r.ok ? "msg" : "msg bad";
  m.textContent = r.ok ? "Get up started" + (r.j && r.j.plan ? ": " + r.j.plan : "") + ". STOP stops it." : "Get up refused: " + reason(r);
  pollBehaviourNow();
};
$("bh-stop").onclick = () => { $("bh-msg").className = "msg"; $("bh-msg").textContent = "STOP sent (robot + supervisor)…"; stop(); };   // the page's full STOP
$("bh-resume").onclick = async () => {
  const r = await API.behaviour("resume"), m = $("bh-msg");
  m.className = r.ok ? "msg" : "msg bad"; m.textContent = r.ok ? "Resumed: the runtime's commands go to SONIC again." : "Resume refused: " + reason(r);
  pollBehaviourNow();
};
$("bh-damp").onclick = async () => {
  if (!(await ask("Damp through the supervisor: the motors go limp and the robot falls unless it is supported. Send?"))) return;
  const r = await API.behaviour("damp"), m = $("bh-msg");
  m.className = r.ok ? "msg" : "msg bad"; m.textContent = r.ok ? "Damp sent." : "Damp refused: " + reason(r);
  pollBehaviourNow();
};
$("bh-auto").onchange = async () => {
  const want = $("bh-auto").checked, m = $("bh-msg");
  autoBusy = true;
  if (want && !(await ask("Automatic get-up: after a fall the robot gets up WITHOUT asking you whether the area is clear. Turn it on?"))) { $("bh-auto").checked = false; autoBusy = false; return; }
  const r = await API.behaviour("auto_getup", { value: want });
  autoBusy = false;
  m.className = r.ok ? "msg" : "msg bad"; m.textContent = r.ok ? `Auto get-up ${want ? "on" : "off"}.` : "Auto get-up not changed: " + reason(r);
  if (!r.ok) $("bh-auto").checked = !want;
  pollBehaviourNow();
};

// =================================================================== start
let V = null, M = null;        // the sim's 3D view module, the robot's map module (loaded on demand)
const G = {                    // what view3d.js and map2d.js use from this page
  $, api, bin, toast, esc, single, has, ask, runToGoal, armForTask, startAutoRun, toggleDoor, setDriveMode,
  get S() { return S; }, get plan() { return plan; }, get status() { return status; }, get token() { return token; },
  get mode() { return mode; }, set mode(v) { mode = v; },
};
async function loadPlan() {
  const r = await api("/api/plan");
  if (r.ok && r.j) {
    plan = r.j; $("scene-name").textContent = plan.scene;
    const st = plan.depth.stops; $("depthgrad").style.background = "linear-gradient(90deg," + st.map((c) => `rgb(${c})`).join(",") + ")";
    $("g-d435").textContent = plan.depth.range.d435.join("–") + " m"; $("g-head").textContent = plan.depth.range.head.join("–") + " m";
    if (!has("view3d")) return;
    try { V = (await import("./view3d.js")).start(G); }
    catch (e) { $("loading").textContent = "The 3D view could not load (three.js missing? run ./setup.sh). Everything else works. " + e; }
    return;
  }
  $("scene-name").textContent = r.status === 401 ? "wrong or missing token" : "cannot reach the simulator";
  $("armmsg").className = "msg bad";
  $("armmsg").textContent = r.status === 401 ? "Wrong or missing token: open the address the launcher printed (it ends in #token=…)." : "Cannot reach the simulator, retrying…";
  if (r.status !== 401) setTimeout(loadPlan, 2000);
}
function startSim() {
  mode = "ros";
  $("pip-name").textContent = SIM_PIP[0][1];
  $("conntext").textContent = "Without heartbeats the robot stops by itself. Retrying…";
  try { const wk = new Worker("hbworker.js"); wk.onmessage = () => beatSim(); wk.onerror = () => setInterval(beatSim, 100); }
  catch (e) { setInterval(beatSim, 100); }
  setInterval(pullCameras, 250);
  loadPlan();
}
async function startRobot() {
  $("scene-name").textContent = location.host;
  $("conntext").textContent = "No status from the robot. Without heartbeats it disarms by itself (deadman). Retrying…";
  for (const [id, v] of [["spd", 25], ["trn", 50]]) { const e = $(id); e.min = 0; e.max = 100; e.step = 1; e.value = v; }
  setDriveMode("teleop");
  setInterval(beatRobot, 100);
  setInterval(single(pollStatus), 250);
  setInterval(single(pollPlots), 500);
  setInterval(pullCameras, 500);
  setInterval(single(pollLogs), 5000); setTimeout(pollLogs, 500);
  setInterval(single(pollWalk), 1000); setTimeout(pollWalk, 300);
  setInterval(single(pollRes), 2000);
  setInterval(single(pollTask), 1000);
  try { M = (await import("./map2d.js")).start(G); } catch (e) { $("mapinfo").textContent = "map view failed to load: " + e; }
}
async function boot() {
  if (!token) { askToken(); return; }
  const r = await api("/api/capabilities", undefined, 4000);
  if (r.status === 401) return;                                    // the token card is open
  if (!r.ok || !r.j || !Array.isArray(r.j.panels)) { $("scene-name").textContent = "cannot reach the server, retrying…"; setTimeout(boot, 2000); return; }
  CAPS = r.j; ROBOT = CAPS.backend === "robot";
  document.body.classList.add(ROBOT ? "robot" : "sim");
  document.querySelectorAll("[data-cap]").forEach((el) => el.classList.toggle("capoff", !el.dataset.cap.split(/\s+/).some(has)));
  document.body.classList.remove("nocaps");
  document.title = CAPS.title; $("brand").textContent = CAPS.title;
  initTell(); renderSliders();
  setInterval(updateWarn, 250);
  setInterval(single(pollBehaviour), 500); pollBehaviour();
  if (ROBOT) startRobot(); else startSim();
}
boot();
