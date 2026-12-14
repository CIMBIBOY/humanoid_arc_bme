// G1 operator UI. No external libraries. Talks to g1_runtime/web/server.py by JSON polling.
"use strict";
(function () {
  const $ = (id) => document.getElementById(id);
  const clientId = "ui-" + Math.random().toString(36).slice(2, 10);
  let token = "";
  const m = location.hash.match(/token=([^&]+)/);
  if (m) {
    token = decodeURIComponent(m[1]);
    try { sessionStorage.setItem("g1token", token); } catch (e) { /* storage blocked */ }
    history.replaceState(null, "", location.pathname);
  } else {
    try { token = sessionStorage.getItem("g1token") || ""; } catch (e) { token = ""; }
  }
  if (!token) $("tokencard").hidden = false;
  $("tokenset").onclick = () => {
    token = $("tokenin").value.trim();
    try { sessionStorage.setItem("g1token", token); } catch (e) { /* ignore */ }
    $("tokencard").hidden = !token;
  };

  async function api(path, body, timeoutMs) {
    const opt = { method: body === undefined ? "GET" : "POST", headers: { "Authorization": "Bearer " + token, "X-Client": clientId } };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), timeoutMs || 2000);
    opt.signal = ac.signal;
    let r;
    let j = null;
    try { r = await fetch(path, opt); j = await r.json(); } catch (e) { if (!r) throw e; j = null; } finally { clearTimeout(timer); }   // the abort timer also covers the body read (review LOW-5)
    if (r.status === 401) $("tokencard").hidden = false;
    return { status: r.status, ok: r.ok, data: j };
  }

  // ------------------------------------------------------------ STOP (always works, also without the token)
  // "STOP CONFIRMED" is shown only after the server answered that the supervisor latched it; no answer within 300 ms
  // (or an unconfirmed answer) shows "STOP NOT CONFIRMED: use the remote". STOP is re-sent until confirmed (max 5 tries).
  let stopSeq = 0;
  async function stop() {
    pad = null; keys.clear(); holdBtn = false;
    const seq = ++stopSeq;
    const msg = $("armmsg");
    msg.textContent = "STOP sending..."; msg.className = "msg stopwait";
    const warn = setTimeout(() => { if (seq === stopSeq && msg.className !== "msg stopok") { msg.textContent = "STOP NOT CONFIRMED: use the remote"; msg.className = "msg stopfail"; } }, 300);
    for (let i = 0; i < 5 && seq === stopSeq; i++) {
      const ac = new AbortController(); const t = setTimeout(() => ac.abort(), 300);
      try {
        const r = await fetch("/api/stop", { method: "POST", signal: ac.signal, headers: token ? { "Authorization": "Bearer " + token, "X-Client": clientId } : {} });
        const j = await r.json();
        if (r.ok && j && j.confirmed) { clearTimeout(warn); msg.textContent = "STOP CONFIRMED (" + j.state + ", latched)"; msg.className = "msg stopok"; return; }
      } catch (e) { /* retry */ } finally { clearTimeout(t); }
    }
    clearTimeout(warn);
    if (seq === stopSeq) { msg.textContent = "STOP NOT CONFIRMED: use the remote"; msg.className = "msg stopfail"; }
  }
  $("stop").onclick = stop;
  document.addEventListener("keydown", (e) => {
    const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName);
    if (e.key === "Escape" || (!typing && (e.code === "Space" || e.key === "r" || e.key === "R"))) { e.preventDefault(); stop(); return; }
    if (!typing) keys.add(e.key.toLowerCase());
  });
  document.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  window.addEventListener("blur", () => { keys.clear(); pad = null; holdBtn = false; });
  document.addEventListener("visibilitychange", () => { keys.clear(); pad = null; holdBtn = false; });

  // ------------------------------------------------------------ inputs
  const keys = new Set();
  let status = null, lastStatusOk = 0, mode = "teleop";
  let pad = null; // [-1..1] x (turn), y (forward) while the pad is pressed (hold to run)
  let holdBtn = false; // HOLD TO RUN button pressed (curvature / waypoints / ros)
  const holdNow = () => holdBtn || keys.has("g"); // path (curvature): the G key is a second HOLD input, release = stop
  // ros (tasks) and waypoints: no hold-to-run (operator 2026-12-14), STOP / Space / Esc is the brake. "Released" is still sent while the
  // server asks for it (after ARM or a link gap), else it would never start.
  const runNow = () => !needNeutral;
  const env = () => (status && status.limits) || { vx_min: 0, vx_max: 0, vy_max: 0, wz_max: 0 };
  const scale = () => Math.min(1, Math.max(0, Number($("scale").value) / 100));
  const tscale = () => Math.min(1, Math.max(0, Number($("tscale").value) / 100));
  const MIN_WALK = 0.3;   // the robot does not step below this (dead band); the slider label shows the real speed
  function scaleLabels() {
    const e = env(), v = scale() * e.vx_max, w = tscale() * e.wz_max;
    $("scaleval").textContent = $("scale").value + "% = " + v.toFixed(2) + " m/s" + (v < MIN_WALK ? " (too slow: robot will not step)" : "");
    $("scaleval").style.color = v < MIN_WALK ? "#f87171" : "";
    $("tscaleval").textContent = $("tscale").value + "% = " + w.toFixed(2) + " rad/s (" + Math.round(w * 57.3) + " deg/s)";
  }
  for (const id of ["scale", "tscale", "cv", "ck"]) {
    $(id).oninput = () => { if (id === "scale" || id === "tscale") { scaleLabels(); return; } $(id + "val").textContent = (id === "scale" || id === "tscale") ? $(id).value + "%" : (id === "ck" ? (Number($(id).value) / 100).toFixed(2) : $(id).value); };
  }
  const clampv = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  // Velocity is non-zero ONLY while the pad is pressed or a drive key is held (no persistent slider as a motion source).
  function teleopCmd() {
    const e = env(), s = scale();
    let fx = 0, fy = 0, fw = 0, src = "none";
    if (pad) { fx = pad.y; fw = -pad.x; src = "pad"; }
    else if (["w", "s", "a", "d", "q", "e"].some((k) => keys.has(k))) {
      fx = (keys.has("w") ? 1 : 0) - (keys.has("s") ? 1 : 0);
      fw = (keys.has("q") ? 1 : 0) - (keys.has("e") ? 1 : 0);  // Q/E turn (left/right)
      fy = (keys.has("a") ? 1 : 0) - (keys.has("d") ? 1 : 0);  // A/D strafe (left/right)
      src = "keys";
    }
    const held = src !== "none";
    // reverse is all or nothing: the speed slider scaled it below the 0.3 m/s the robot starts walking at (2026-12-14: S never stepped).
    // A stick pushed only slightly back (sideways, turning) does not reverse.
    const vx = !held ? 0 : fx >= 0 ? clampv(fx * e.vx_max * s, e.vx_min, e.vx_max) : fx < -0.3 ? e.vx_min : 0;
    return { mode: "teleop", held: held, vx: vx, vy: held ? clampv(fy * e.vy_max * s, -e.vy_max, e.vy_max) : 0,
             wz: held ? clampv(fw * e.wz_max * tscale(), -e.wz_max, e.wz_max) : 0, src: src };
  }

  function curvatureCmd() {
    const e = env(), c = Number($("cv").value) / 100;
    const v = holdNow() ? clampv(c * (c >= 0 ? e.vx_max : -e.vx_min), e.vx_min, e.vx_max) : 0;
    return { mode: "curvature", held: holdNow(), v: v, kappa: Number($("ck").value) / 100 };
  }

  // tasks ("bring me the cup"): send a sentence, show what the task is doing
  const sayShow = (r) => { if (r.data) $("saymsg").textContent = r.data.ok ? `${r.data.state} ${r.data.phase} ${r.data.message}` : r.data.reason; };
  // never window.confirm(): it freezes the page, the heartbeat stops and the robot disarms. A button on the page instead.
  let sayPending = null;
  const say = async (text, accept) => {
    sayPending = null; $("sayok").hidden = true;
    $("saytext").blur();                                  // Space must reach STOP, not the text box
    try {
      const r = await api("/api/say", accept ? { text, accept: true } : { text }, 8000);
      if (r.data && r.data.confirm) { sayPending = text; $("sayok").hidden = false; $("saymsg").textContent = r.data.confirm; } else sayShow(r);
    } catch (e) { $("saymsg").textContent = "no answer"; }
  };
  $("sayok").onclick = async () => {
    if (!sayPending) return;
    const text = sayPending, tab = document.querySelector('#modetabs button[data-mode="ros"]');
    if (mode !== "ros" && tab) { tab.click(); await new Promise((done) => setTimeout(done, 400)); }   // a task runs in the ROS tab only
    say(text, true);
  };
  $("saysend").onclick = () => say($("saytext").value);
  for (const b of document.querySelectorAll("[data-say]")) b.onclick = () => say(b.dataset.say);
  let sayTaskSeen = false;
  setInterval(async () => {
    if (!sayTaskSeen && !$("saymsg").textContent) return;
    try { const r = await api("/api/say", {}, 1500); if (r.data && r.data.state === "running") { sayTaskSeen = true; sayShow(r); } else if (sayTaskSeen) { sayTaskSeen = false; sayShow(r); } } catch (e) { /* link shown elsewhere */ }
  }, 1000);

  const hb = $("holdbtn");
  hb.addEventListener("pointerdown", (ev) => { hb.setPointerCapture(ev.pointerId); holdBtn = true; hb.classList.add("on"); });
  const holdUp = () => { holdBtn = false; hb.classList.remove("on"); };
  hb.addEventListener("pointerup", holdUp); hb.addEventListener("pointercancel", holdUp); hb.addEventListener("lostpointercapture", holdUp);

  // joystick pad
  const padEl = $("pad"), pctx = padEl.getContext("2d");
  function padPos(ev) {
    const r = padEl.getBoundingClientRect();
    let x = ((ev.clientX - r.left) / r.width) * 2 - 1, y = -(((ev.clientY - r.top) / r.height) * 2 - 1);
    const n = Math.hypot(x, y); if (n > 1) { x /= n; y /= n; }
    return { x: x, y: y };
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
    pctx.fillStyle = pad ? "#6aa9ff" : "#3a434e";
    pctx.beginPath(); pctx.arc(w / 2 + p.x * w / 2 * 0.9, h / 2 - p.y * h / 2 * 0.9, 18, 0, 2 * Math.PI); pctx.fill();
  }

  // mode tabs
  for (const b of document.querySelectorAll("#modetabs button")) {
    b.onclick = () => {
      mode = b.dataset.mode;
      for (const o of document.querySelectorAll("#modetabs button")) o.classList.toggle("on", o === b);
      for (const p of ["teleop", "curvature", "waypoints", "ros"]) $("pane-" + p).hidden = p !== mode;
      $("holdbtn").hidden = mode !== "curvature"; holdUp(); pad = null;
    };
  }

  // ------------------------------------------------------------ heartbeat (the deadman): 10 Hz while this tab is visible
  let hbSeq = Date.now(), hbInFlight = 0, loopDown = false, needNeutral = false;   // up to 3 heartbeats in flight: ONE slow request must not leave a gap (2026-12-02: 8+ deadman disarms on 0.30-0.32 s gaps)
  setInterval(async () => {
    drawPad();
    if (!token || hbInFlight >= 3 || document.visibilityState !== "visible") return;
    let body = mode === "teleop" ? teleopCmd() : mode === "curvature" ? curvatureCmd() : { mode: mode, held: runNow() };
    body.seq = ++hbSeq;                                        // monotonic per page: the server drops a reordered older frame (a late held=true never moves the robot)
    hbInFlight++;
    try {
      const r = await api("/api/heartbeat", body, 600);
      if (r.status === 503) loopDown = true;
      else if (r.ok) { loopDown = false; needNeutral = !!(r.data && r.data.need_neutral); }
      if (!r.ok && r.data && !String($("armmsg").className).includes("stop")) $("armmsg").textContent = r.data.error || "";
    } catch (e) { /* link indicator handles it */ }
    hbInFlight--;
  }, 100);

  // ------------------------------------------------------------ arm / disarm / damp / controller
  // One click: the server still runs its two-step protocol (request -> typed phrase -> confirm); the page performs both steps
  // itself (operator's request 2026-11-13). Preflight, the held-neutral rule and the deadman are unchanged.
  $("armbtn").onclick = async () => {
    $("armmsg").textContent = "arming...";
    const r = await api("/api/arm/request", {});
    if (!r.ok) { $("armmsg").textContent = (r.data && r.data.error) || "arm request refused"; return; }
    const c = await api("/api/arm/confirm", { text: r.data.type_this });
    $("armmsg").textContent = c.data ? (c.data.ok ? "ARMED: release every key once before driving" : "refused: " + (c.data.reason || c.data.error)) : "no answer";
  };
  $("armcancel").onclick = () => { $("armbox").hidden = true; };
  $("armconfirm").onclick = async () => {
    const r = await api("/api/arm/confirm", { text: $("armtext").value });
    $("armbox").hidden = true;
    $("armmsg").textContent = r.data ? (r.data.ok ? "ARMED" : "refused: " + (r.data.reason || r.data.error)) : "no answer";
  };
  $("armtext").addEventListener("keydown", (e) => { if (e.key === "Enter") $("armconfirm").click(); });
  $("disarmbtn").onclick = () => api("/api/disarm", {});
  $("resetbtn").onclick = () => api("/api/reset_stop", {});
  $("dampbtn").onclick = async () => {
    if (!confirm("Damp: the robot goes limp and falls unless it is supported (gantry / rope). Send?")) return;
    const r = await api("/api/damp", {});
    $("armmsg").textContent = r.data ? (r.data.result || r.data.error) : "";
  };
  $("ctlsel").onchange = async () => {
    const r = await api("/api/controller", { name: $("ctlsel").value });
    if (!r.ok) $("armmsg").textContent = (r.data && (r.data.reason || r.data.error)) || "refused";
  };
  $("relbtn").onclick = async () => {
    const r = await api("/api/release_vendor", { text: $("reltext").value });
    $("armmsg").textContent = r.data ? (r.data.reason || r.data.error) : "";
  };
  $("wpsend").onclick = async () => {
    const wps = $("wps").value.split("\n").map((l) => l.trim().split(/[\s,]+/).map(Number)).filter((a) => a.length >= 2 && a.every(isFinite));
    const r = await api("/api/waypoints", { waypoints: wps });
    $("armmsg").textContent = r.data ? (r.data.ok ? `${wps.length} waypoints sent` : r.data.reason) : "";
  };

  // ------------------------------------------------------------ status
  const fmt = (x, d = 2) => (x === null || x === undefined ? "-" : Number(x).toFixed(d));
  function li(text, cls) { const e = document.createElement("li"); e.textContent = text; if (cls) e.className = cls; return e; }
  function render(s) {
    const sup = s.supervisor, armed = sup.state === "armed";
    const b = $("badge");
    const noLoop = loopDown || s.loop_hz < (s.loop_hz_min || 40) || (s.loop_age_ms !== null && s.loop_age_ms > 200);
    b.textContent = noLoop ? "NO CONTROL LOOP" : s.fault ? "FAULT: " + s.fault : armed ? (needNeutral ? "ARMED: release input" : sup.held ? "ARMED: MOVING" : "ARMED") : sup.stop_latched ? "STOP LATCHED" : "DISARMED";
    b.className = "badge " + (noLoop || s.fault ? "lost" : armed ? "armed" : sup.stop_latched ? "latched" : "disarmed");
    $("ctl").textContent = s.controller; $("age").textContent = s.state_age_ms === null ? "none" : fmt(s.state_age_ms, 0) + " ms";
    scaleLabels(); { const c = s.cmd || [0, 0, 0]; $("sent").textContent = fmt(c[0], 2) + " m/s, " + fmt(c[1], 2) + " side, " + fmt(c[2], 2) + " rad/s" + (Math.hypot(c[0], c[1]) > 0.01 && Math.hypot(c[0], c[1]) < MIN_WALK ? " (below 0.3: idle)" : ""); }
    $("loophz").textContent = fmt(s.loop_hz, 0) + " Hz"; $("hbhz").textContent = fmt(sup.heartbeat_hz, 0) + " Hz";
    $("cmdtxt").textContent = s.cmd.map((x) => fmt(x)).join(" ");
    const sel = $("ctlsel");
    if (sel.options.length !== s.controllers.length) {
      sel.innerHTML = "";
      for (const n of s.controllers) { const o = document.createElement("option"); o.value = o.textContent = n; sel.appendChild(o); }
    }
    if (document.activeElement !== sel) sel.value = s.controller;
    sel.disabled = armed; $("armbtn").disabled = armed || sup.stop_latched; $("disarmbtn").disabled = !armed;
    $("resetbtn").disabled = !sup.stop_latched && !(s.controller_status && s.controller_status.fault);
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
    $("robot").textContent = JSON.stringify({ tilt_deg: s.tilt_deg, imu: s.imu, meta: s.meta, controller: s.controller_status,
      shadow: s.shadow, owner: s.owner, mode: s.mode, run_dir: s.run_dir, battery: "UNKNOWN (not in rt/lowstate)" }, null, 1);
    $("lowcmd").hidden = !(s.lowcmd && s.lowcmd.enabled);
    $("goalstate").textContent = s.nav && s.nav.goal_path_points ? `route${s.nav.partial ? " (part of the way, the rest not mapped yet)" : ""}: ${s.nav.goal_stopped || s.nav.state}, replans ${s.nav.replans}` : "";
    $("navinfo").textContent = s.nav ? JSON.stringify(s.nav) : "No navigation module loaded (config nav_module): waypoints disabled.";
    $("wpsend").disabled = !s.nav;
    const ev = $("events"); ev.innerHTML = "";
    for (const e of s.events.slice().reverse()) {
      const t = e.event === "transition" ? `${fmt(e.t, 2)} ${e.from} -> ${e.to} (${e.reason}${e.detail ? ": " + e.detail : ""})` : `${fmt(e.t, 2)} ${e.event} ${JSON.stringify(Object.fromEntries(Object.entries(e).filter(([k]) => !["t", "event"].includes(k))))}`;
      ev.appendChild(li(t));
    }
    const cams = $("cams");
    for (const n of s.cameras) {
      if (!document.getElementById("cam-" + n)) { const im = document.createElement("img"); im.id = "cam-" + n; im.alt = n; cams.appendChild(im); }
    }
  }
  async function pollStatus() {
    if (token) {
      try {
        const r = await api("/api/status");
        if (r.ok) { status = r.data; lastStatusOk = Date.now(); render(status); }
      } catch (e) { /* link lost */ }
    }
    const lost = Date.now() - lastStatusOk > 1000;
    $("link").textContent = lost ? "LOST" : "ok";
    if (lost) { $("badge").textContent = "NO LINK"; $("badge").className = "badge lost"; }
  }
  setInterval(pollStatus, 250);

  // ------------------------------------------------------------ plots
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
    const pad = (hi - lo) * 0.1; lo -= pad; hi += pad;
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
    try {
      const r = await api("/api/plots?since=" + since);
      if (r.ok && r.data.length) { rows = rows.concat(r.data); since = rows[rows.length - 1].wall; const cut = since - 60; rows = rows.filter((x) => x.wall >= cut); }
    } catch (e) { return; }
    plot($("plotv"), [{ k: "vx_target", c: "--c1" }, { k: "vx", c: "--c2" }, { k: "wz", c: "--c3" }, { k: "gyro_z", c: "--c4" }]);
    plot($("plots"), [{ k: "state_age_ms", c: "--c5" }, { k: "tilt_deg", c: "--c6" }, { k: "loop_hz", c: "--c7", f: 0.1 }]);
  }
  setInterval(pollPlots, 500);

  // ------------------------------------------------------------ camera and logs
  setInterval(() => {
    if (!status || !token) return;
    for (const n of status.cameras) { const im = document.getElementById("cam-" + n); if (im) im.src = `/api/camera/${encodeURIComponent(n)}.png?token=${encodeURIComponent(token)}&t=${Date.now()}`; }
  }, 500);
  async function pollLogs() {
    if (!token) return;
    const r = await api("/api/logs"); if (!r.ok) return;
    const ul = $("logs"); ul.innerHTML = "";
    for (const f of r.data) {
      const e = document.createElement("li"), a = document.createElement("a");
      a.href = `/api/logs/${encodeURIComponent(f.name)}?token=${encodeURIComponent(token)}`; a.textContent = `${f.name} (${(f.bytes / 1024).toFixed(0)} kB)`;
      a.download = f.name; e.appendChild(a); ul.appendChild(e);
    }
  }
  setInterval(pollLogs, 5000); setTimeout(pollLogs, 500);

  // ------------------------------------------------------------ map: voxelized lidar, DLIO pose, trail, click-to-goal
  // The server sends a few thousand 10 cm voxels (odom frame) and the pose/trail; nothing here can move the robot except
  // "Send goal", which only LOADS a path: the robot still needs ARM and a held HOLD TO RUN / G key (release = stop).
  const mapEl = $("mapcv"), mctx = mapEl.getContext("2d");
  let mapData = null, mapPts = [], mapVoxel = 0.1, mapVersion = -1, mapScale = 40, mapCenter = [0, 0], mapGoal = null, mapBusy = false;
  const heightColors = Array.from({ length: 12 }, (_, i) => `hsl(${240 - i * 22}, 85%, 55%)`);
  // ---- 3D view: orbit camera (drag = orbit, wheel = zoom, click = place goal on the floor), plain canvas-2D perspective projection
  let camYaw = Math.PI + 0.0, camPitch = 0.75, camDist = 6;           // looking at the robot from behind and above
  function camState() {
    const w = mapEl.width, h = mapEl.height, pose = mapData && mapData.pose;
    if (pose && $("mapfollow").checked) mapCenter = [pose.x, pose.y];
    const zc = 0;                                                      // the map is ground-referenced (mapview level_floor)
    const T = [mapCenter[0], mapCenter[1], zc + 0.4];
    const yaw = (pose && $("mapfollow").checked ? pose.yaw : 0) + camYaw;
    const cp = Math.cos(camPitch), C = [T[0] + camDist * cp * Math.cos(yaw), T[1] + camDist * cp * Math.sin(yaw), T[2] + camDist * Math.sin(camPitch)];
    let f = [T[0] - C[0], T[1] - C[1], T[2] - C[2]]; const fl = Math.hypot(...f); f = f.map((v) => v / fl);
    let r = [f[1], -f[0], 0]; const rl = Math.hypot(r[0], r[1]) || 1; r = r.map((v) => v / rl);   // f x up(0,0,1)
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    return { w, h, C, f, r, u, fpx: 0.866 * h, zFloor: zc };
  }
  let cam = null;
  const proj = (x, y, z) => {
    const vx = x - cam.C[0], vy = y - cam.C[1], vz = z - cam.C[2];
    const zc = vx * cam.f[0] + vy * cam.f[1] + vz * cam.f[2];
    if (zc < 0.15) return null;
    return [cam.w / 2 + cam.fpx * (vx * cam.r[0] + vy * cam.r[1] + vz * cam.r[2]) / zc,
            cam.h / 2 - cam.fpx * (vx * cam.u[0] + vy * cam.u[1] + vz * cam.u[2]) / zc, zc];
  };
  const unprojectFloor = (px, py) => {
    const dx = (px - cam.w / 2) / cam.fpx, dy = (py - cam.h / 2) / cam.fpx;
    const d = [0, 1, 2].map((i) => cam.f[i] + dx * cam.r[i] - dy * cam.u[i]);
    if (d[2] >= -1e-6) return null;
    const t = (cam.zFloor - cam.C[2]) / d[2];
    return [cam.C[0] + t * d[0], cam.C[1] + t * d[1]];
  };
  const line3 = (pts, color, width, dash) => {
    mctx.strokeStyle = color; mctx.lineWidth = width; mctx.setLineDash(dash || []); mctx.beginPath(); let pen = false;
    for (const [x, y, z] of pts) { const p = proj(x, y, z); if (!p) { pen = false; continue; } if (pen) mctx.lineTo(p[0], p[1]); else mctx.moveTo(p[0], p[1]); pen = true; }
    mctx.stroke(); mctx.setLineDash([]);
  };

  function drawMap() {
    cam = camState();
    const w = cam.w, h = cam.h, pose = mapData && mapData.pose;
    mctx.fillStyle = "#0f1317"; mctx.fillRect(0, 0, w, h);
    const zf = cam.zFloor, cx = Math.round(mapCenter[0]), cy = Math.round(mapCenter[1]);
    const grid = [];                                                    // 1 m floor grid around the view centre
    for (let i = -8; i <= 8; i++) { grid.push([[cx + i, cy - 8, zf], [cx + i, cy + 8, zf]], [[cx - 8, cy + i, zf], [cx + 8, cy + i, zf]]); }
    for (const g of grid) line3(g, "#1d242b", 1);
    drawCost(zf);                                                       // on the floor, under the points
    // points: nearest last (painter's order), size grows as they get close
    const n = $("ptson").checked ? mapPts.length / 3 : 0, order = [], px = [], py = [], pd = [], pb = [];
    for (let i = 0; i < n; i++) {
      const x = mapPts[3 * i] * mapVoxel, y = mapPts[3 * i + 1] * mapVoxel, z = mapPts[3 * i + 2] * mapVoxel;
      const p = proj(x, y, z); if (!p || p[0] < -8 || p[0] > w + 8 || p[1] < -8 || p[1] > h + 8) continue;
      px.push(p[0]); py.push(p[1]); pd.push(p[2]); pb.push(Math.max(0, Math.min(11, Math.floor((z - zf) / 0.25)))); order.push(px.length - 1);
    }
    order.sort((a, b) => pd[b] - pd[a]);
    let last = -1;
    for (const k of order) {
      if (pb[k] !== last) { mctx.fillStyle = heightColors[pb[k]]; last = pb[k]; }
      const s = Math.max(1.5, Math.min(9, mapVoxel * cam.fpx / pd[k]));
      mctx.fillRect(px[k] - s / 2, py[k] - s / 2, s, s);
    }
    drawScan(zf, pose);
    if (mapData && mapData.trail && mapData.trail.length > 1) line3(mapData.trail.map(([x, y]) => [x, y, zf + 0.03]), "#ffffff", 2);
    if (mapData && mapData.goal && mapData.goal.length > 1) line3(mapData.goal.map(([x, y]) => [x, y, zf + 0.05]), "#2fa86b", 3, [8, 6]);
    if (mapGoal) {                                                       // the clicked, not yet sent goal: a pole with a ring
      line3([[mapGoal[0], mapGoal[1], zf], [mapGoal[0], mapGoal[1], zf + 1.0]], "#f0a35e", 3);
      const ring = []; for (let a = 0; a <= 24; a++) ring.push([mapGoal[0] + 0.25 * Math.cos(a * Math.PI / 12), mapGoal[1] + 0.25 * Math.sin(a * Math.PI / 12), zf + 0.03]);
      line3(ring, "#f0a35e", 3);
    }
    if (pose) {                                                          // robot: a 0.35 x 0.45 x 1.3 m box and a heading arrow on the floor
      const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw), col = pose.healthy ? "#e0483e" : "#777";
      const at = (fx, fy, z) => [pose.x + fx * c - fy * s, pose.y + fx * s + fy * c, zf + z];
      const bot = [[0.2, 0.22], [0.2, -0.22], [-0.2, -0.22], [-0.2, 0.22], [0.2, 0.22]];
      line3(bot.map(([fx, fy]) => at(fx, fy, 0.02)), col, 2); line3(bot.map(([fx, fy]) => at(fx, fy, 1.3)), col, 2);
      for (const [fx, fy] of bot.slice(0, 4)) line3([at(fx, fy, 0.02), at(fx, fy, 1.3)], col, 2);
      line3([at(0.2, 0, 0.03), at(0.7, 0, 0.03)], "#ffd166", 4);
    }
    mctx.fillStyle = "#9aa3ad"; mctx.font = "12px system-ui";
    mctx.fillText("drag: orbit   wheel: zoom   click: place goal on the floor   colour = height above the floor", 8, h - 8);
  }

  // ---- live lidar scan + what the obstacle guard sees (2 Hz, read-only): the thinned scan in the body frame, the guard's zone, the returns behind
  // its reading (red; the ones it USED are big), and the returns it IGNORES because they are closer than min_range (magenta: the robot's own body / arms)
  let scan = null, scanBusy = false;
  async function pollScan() {
    if (!token || scanBusy || document.visibilityState !== "visible" || !$("scanon").checked) return;
    scanBusy = true;
    try {
      const r = await api("/api/lidar3d", undefined, 1500);
      if (r.ok) { scan = r.data; showScanInfo(); } else if (r.status === 404) { scan = null; $("scaninfo").textContent = "no lidar guard on this server (start serve with the lidar obstacle source)"; }
    } catch (e) { /* link indicator handles it */ }
    scanBusy = false;
    drawMap();
  }
  setInterval(pollScan, 1000);
  const fmtD = (g) => (g && g.distance !== null && g.distance !== undefined ? g.distance.toFixed(2) + " m" : (scan && scan.stale ? "NO READING" : "clear"));
  function showScanInfo() {
    if (!scan || !scan.scan) { $("scaninfo").textContent = "no lidar scan yet"; return; }
    const z = scan.zone, ob = status && status.obstacle;
    $("scaninfo").textContent = `GUARD  forward ${fmtD(scan.fwd)}  rear ${fmtD(scan.rear)}${ob ? "  stage: " + ob.reason + (ob.cap !== null && ob.cap !== undefined ? " cap " + Number(ob.cap).toFixed(2) + " m/s" : "") : ""}` +
      `   | scan ${scan.stale ? "STALE " : ""}${Number(scan.age_s).toFixed(2)} s old, ${scan.n_points} pts` +
      `   | ignored (closer than ${z.min_range} m: own body?) ${scan.ignored_near_count || 0}` +
      `   | zone x ${z.min_range}-${z.max_range} m, half width ${z.half_width} m, height ${z.z_min}-${z.z_max} m, needs ${z.min_hits} returns`;
  }
  function drawScan(zf, pose) {
    if (!scan || !scan.scan || !$("scanon").checked) return;
    const c = pose ? Math.cos(pose.yaw) : 1, sn = pose ? Math.sin(pose.yaw) : 0, ox = pose ? pose.x : 0, oy = pose ? pose.y : 0;
    const W = (x, y, z) => [ox + x * c - y * sn, oy + x * sn + y * c, zf + z];      // body frame (x forward, y left, z up from the ground) -> view frame
    const P = scan.points || [], n = Math.floor(P.length / 3), px = [], py = [], pd = [], pb = [], order = [];
    for (let i = 0; i < n; i++) {
      const z = P[3 * i + 2] / 100, w = W(P[3 * i] / 100, P[3 * i + 1] / 100, z), q = proj(w[0], w[1], w[2]);
      if (!q || q[0] < -4 || q[0] > cam.w + 4 || q[1] < -4 || q[1] > cam.h + 4) continue;
      px.push(q[0]); py.push(q[1]); pd.push(q[2]); pb.push(Math.max(0, Math.min(11, Math.floor(z / 0.25)))); order.push(px.length - 1);
    }
    order.sort((a, b) => pd[b] - pd[a]);
    let last = -1;
    for (const k of order) {                                                        // small points, about the real 3 cm cell: a clear cloud, not blocks
      if (pb[k] !== last) { mctx.fillStyle = heightColors[pb[k]]; last = pb[k]; }
      const sz = Math.max(1.5, Math.min(4, 0.03 * cam.fpx / pd[k]));
      mctx.fillRect(px[k] - sz / 2, py[k] - sz / 2, sz, sz);
    }
    const z0 = scan.zone, ob = status && status.obstacle, st = ob && ob.reason;
    const zc = st === "blocked" ? "#ff4d4d" : st === "capped" ? "#fbbf24" : "#4ade80";
    for (const dir of [1, -1]) {                                                    // the guard's zone, forward and rear
      const x0 = dir * z0.min_range, x1 = dir * z0.max_range, hw = z0.half_width;
      const ring = (x, zz) => [[x, -hw, zz], [x, hw, zz]];
      const lo = [[x0, -hw, z0.z_min], [x1, -hw, z0.z_min], [x1, hw, z0.z_min], [x0, hw, z0.z_min], [x0, -hw, z0.z_min]];
      const hi = lo.map(([x, y]) => [x, y, z0.z_max]);
      const wl = (pts) => line3(pts.map(([x, y, z]) => W(x, y, z)), zc, dir === 1 ? 2 : 1, dir === 1 ? [] : [5, 5]);
      wl(lo); wl(hi);
      for (const [x, y] of lo.slice(0, 4)) wl([[x, y, z0.z_min], [x, y, z0.z_max]]);
    }
    const dot = (arr, col, size) => { mctx.fillStyle = col; for (const h of arr || []) { const w = W(h[0] / 100, h[1] / 100, h[2] / 100), q = proj(w[0], w[1], w[2]); if (q) mctx.fillRect(q[0] - size / 2, q[1] - size / 2, size, size); } };
    if (scan.cells) dot(scan.cells.flat(), "#ffa500", 3);                           // depth guard: every cell it treats as an obstacle (remembered ones too)
    dot(scan.ignored_near, "#e879f9", 4);                                           // returns inside min_range: ignored by the guard
    for (const g of [scan.fwd, scan.rear]) if (g) dot(g.hits, "#ff6b6b", 5);        // returns in the zone
    for (const g of [scan.fwd, scan.rear]) {
      if (!g || !g.used || !g.used.length) continue;
      dot(g.used, "#ffffff", 9); dot(g.used, "#ff1f1f", 6);                          // the returns the reading is made of
      const u = g.used[g.used.length - 1], w = W(u[0] / 100, u[1] / 100, u[2] / 100), a = W(0.2, 0, u[2] / 100), q = proj(w[0], w[1], w[2]);
      line3([a, w], "#ff1f1f", 2, [4, 4]);
      if (q && g.distance !== null && g.distance !== undefined) { mctx.fillStyle = "#ffffff"; mctx.font = "bold 13px system-ui"; mctx.fillText(g.distance.toFixed(2) + " m", q[0] + 8, q[1] - 8); }
    }
  }

  // ---- costmap (view only): cells on the floor of the 3D view, polled at 1 Hz while the box is ticked
  let costData = null, costBusy = false;
  function drawCost(zf) {
    if (!costData || !$("coston").checked) return;
    const r = costData.res;
    const u = costData.unknown || [], ur = costData.unknown_res;               // never seen: grey, under everything else
    mctx.fillStyle = "rgba(150,150,160,0.28)";
    for (let i = 0; i + 1 < u.length; i += 2) {
      const q = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([a, b]) => proj((u[i] + a) * ur, (u[i + 1] + b) * ur, zf));
      if (q.some((p) => !p)) continue;
      mctx.beginPath(); mctx.moveTo(q[0][0], q[0][1]); for (const p of q.slice(1)) mctx.lineTo(p[0], p[1]); mctx.closePath(); mctx.fill();
    }
    for (const [key, colour] of [["margin", "rgba(240,163,94,0.35)"], ["old", "rgba(140,50,50,0.7)"], ["occupied", "rgba(224,72,62,0.9)"]]) {
      const c = costData[key] || [];
      mctx.fillStyle = colour; mctx.beginPath();
      for (let i = 0; i + 1 < c.length; i += 2) {
        const x = c[i] * r, y = c[i + 1] * r;
        const q = [proj(x, y, zf), proj(x + r, y, zf), proj(x + r, y + r, zf), proj(x, y + r, zf)];
        if (q.some((v) => !v)) continue;
        mctx.moveTo(q[0][0], q[0][1]); for (let k = 1; k < 4; k++) mctx.lineTo(q[k][0], q[k][1]); mctx.closePath();
      }
      mctx.fill();
    }
  }
  async function pollCost() {
    if (costBusy || !$("coston").checked) return;
    costBusy = true;
    try { const r = await api("/api/costmap", undefined, 1500); costData = r.status === 200 ? r.data : null; }
    catch (e) { costData = null; }
    finally { costBusy = false; }
  }
  setInterval(pollCost, 1000);
  async function pollMap() {
    if (!token || mapBusy || document.visibilityState !== "visible") return;
    mapBusy = true;
    try {
      const r = await api("/api/map?since=" + mapVersion + ($("ptson").checked ? "" : "&pts=0"), undefined, 1500);
      if (r.status === 404) { $("mapinfo").textContent = "(no map: start serve with --autonomy and DLIO / the lidar running)"; mapData = null; }
      else if (r.ok) {
        mapData = r.data; mapVoxel = r.data.voxel;
        if (r.data.pts) { mapPts = r.data.pts; mapVersion = r.data.version; }
        const p = r.data.pose;
        $("mapinfo").textContent = p ? `pose ${p.x.toFixed(2)}, ${p.y.toFixed(2)} m  yaw ${(p.yaw * 180 / Math.PI).toFixed(0)} deg` +
          `  sigma ${p.sigma_m === null || p.sigma_m === undefined ? "?" : p.sigma_m.toFixed(2)} m  ${p.healthy ? "" : "UNHEALTHY  "}` +
          `fixes ${r.data.pose_fixes}  voxels ${r.data.voxels}` : "(waiting for the DLIO pose)";
        const ob = status && status.obstacle;                                // the stage that slows / stops EVERY drive mode
        if (ob) $("mapinfo").textContent += `  | obstacle: ${ob.reason}${ob.distance === null || ob.distance === undefined ? "" : " d=" + Number(ob.distance).toFixed(2) + " m"}` +
          `${ob.scale < 1 ? " SLOWED x" + Number(ob.scale).toFixed(2) : ""}${ob.warning ? "  [" + ob.warning + "]" : ""}`;
      }
    } catch (e) { /* link indicator handles it */ }
    mapBusy = false;
    drawMap();
  }
  setInterval(pollMap, 500);

  let drag = null;
  mapEl.addEventListener("pointerdown", (ev) => { mapEl.setPointerCapture(ev.pointerId); drag = { x: ev.clientX, y: ev.clientY, moved: false }; });
  mapEl.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.hypot(dx, dy) > 5) drag.moved = true;
    if (drag.moved) {
      camYaw -= dx * 0.01; camPitch = Math.max(0.12, Math.min(1.55, camPitch + dy * 0.01));
      drag.x = ev.clientX; drag.y = ev.clientY; drawMap();
    }
  });
  mapEl.addEventListener("pointerup", (ev) => {
    if (drag && !drag.moved && cam) {                       // a click places the goal on the floor plane
      const r = mapEl.getBoundingClientRect(), k = mapEl.width / r.width;
      const g = unprojectFloor((ev.clientX - r.left) * k, (ev.clientY - r.top) * k);
      if (g && Math.hypot(g[0] - cam.C[0], g[1] - cam.C[1]) < 40) {
        mapGoal = g; $("goaltxt").textContent = `${g[0].toFixed(2)}, ${g[1].toFixed(2)} m (odom)`; $("goalsend").disabled = false; drawMap();
      }
    }
    drag = null;
  });
  mapEl.addEventListener("pointercancel", () => { drag = null; });
  mapEl.addEventListener("wheel", (ev) => { ev.preventDefault(); camDist = Math.max(1.5, Math.min(40, camDist * (ev.deltaY < 0 ? 0.87 : 1.15))); drawMap(); }, { passive: false });
  $("mapzoomin").onclick = () => { camDist = Math.max(1.5, camDist * 0.77); drawMap(); };
  $("mapzoomout").onclick = () => { camDist = Math.min(40, camDist * 1.3); drawMap(); };
  $("mapview3d").onclick = () => { camPitch = 0.75; camYaw = Math.PI; drawMap(); };
  $("mapviewtop").onclick = () => { camPitch = 1.55; camYaw = Math.PI; drawMap(); };
  $("clrmem").onclick = async () => {
    if (!window.confirm("Clear the obstacle memory? Only if you have SEEN that nothing is in front of, beside or behind the robot's feet.")) return;
    const r = await api("/api/obstacle/clear_memory", { confirm: "CLEAR MEMORY" });
    $("mapinfo").textContent = r.ok ? "obstacle memory cleared" : "refused: " + ((r.data && (r.data.reason || r.data.error)) || "no answer");
  };
  $("ptson").onchange = () => { mapVersion = -1; drawMap(); };
  $("mapclear").onclick = async () => { await api("/api/map/clear", {}); mapVersion = -1; mapPts = []; };
  $("goalsend").onclick = async () => {
    if (!mapGoal) return;
    let r;
    try { r = await api("/api/goto", { goals: [mapGoal] }, 15000); }   // planning a long route can take a while
    catch (e) {                                                         // no answer: the server may still load it, so cancel
      let dropped = false;
      try { dropped = !!((await api("/api/goal/cancel", {})).data || {}).ok; } catch (e2) { /* STOP and disarm still drop the route */ }
      $("goalmsg").textContent = dropped ? "no answer: goal cancelled, send it again" : "no answer and cancel NOT confirmed: press STOP, do not hold HOLD";
      $("goalmsg").className = "msg stopfail";
      return;
    }
    const ok = r.data && r.data.ok;
    $("goalmsg").textContent = ok ? "goal loaded: ARM, then release and hold HOLD TO RUN or G (release = stop)" : "refused: " + ((r.data && (r.data.reason || r.data.error)) || "no answer");
    $("goalmsg").className = "msg " + (ok ? "stopok" : "stopfail");
    if (ok) { $("goalcancel").disabled = false; const t = document.querySelector('#modetabs button[data-mode="waypoints"]'); if (t) t.click(); }
  };
  $("goalcancel").onclick = async () => {
    const r = await api("/api/goal/cancel", {});
    $("goalmsg").textContent = r.data && r.data.ok ? "goal cancelled" : "cancel failed"; $("goalcancel").disabled = true;
    mapGoal = null; $("goaltxt").textContent = "none"; $("goalsend").disabled = true; drawMap();
  };

  // ------------------------------------------------------------ walking settings (SONIC mode, click-to-go speeds)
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
    sel.disabled = !w.armed;
    sel.title = w.armed ? "" : "arm first: arming goes back to slow walk";
    const s = w.sending;
    $("wnow").textContent = s ? `Now sending: ${s.mode === 0 ? "idle" : (w.modes.find((m) => m.id === s.mode) || {}).name + (s.speed > 0 ? " " + s.speed + " m/s" : "")}.` : "";
  }
  async function pollWalk() {
    if (!token || walkEditing || document.visibilityState !== "visible" || document.activeElement === $("wmode")) return;
    try { const r = await api("/api/walk", undefined, 1500); if (r.ok && !walkEditing) showWalk(r.data); } catch (e) { /* the link indicator handles it */ }
  }
  setInterval(pollWalk, 1000); setTimeout(pollWalk, 300);
  async function setWalk(body) {
    const nav = !("mode" in body || "height" in body), out = $(nav ? "navmsg" : "wmsg");
    try {
      const r = await api("/api/walk", body, 3000);
      out.textContent = r.ok ? (nav ? "saved for the next goal" : "mode set") : "refused: " + ((r.data && (r.data.error || r.data.reason)) || "?");
      if (r.ok) showWalk(r.data);
    } catch (e) { out.textContent = "no answer"; }
    walkEditing = false;
  }
  for (const id of ["wspeed", "wturn"]) {
    $(id).oninput = () => { walkEditing = true; $(id + "val").textContent = Number($(id).value).toFixed(2); };
    $(id).onchange = () => setWalk({ [id === "wspeed" ? "speed" : "turn"]: Number($(id).value) });
  }
  $("wmode").onchange = () => {
    const m = walkModes.find((x) => x.id === Number($("wmode").value));
    if (!m) return;
    if (!m.confirm) { setWalk({ mode: m.id }); return; }
    const typed = window.prompt(`${m.name.toUpperCase()}: NEVER RUN ON THIS ROBOT.\n${m.warn}\n${m.id === 2 ? "Forward limit rises to 1.0 m/s; set the speed slider to 80% or more. The guard stops it about 1.6 m short.\n" : ""}Robot on the rope, remote in hand.\nType ${m.confirm}`);
    if (typed === m.confirm) setWalk({ mode: m.id, confirm: typed }); else { $("wmsg").textContent = "mode not changed"; $("wmode").blur(); }
  };
  $("wheight").oninput = () => { walkEditing = true; $("wheightval").textContent = Number($("wheight").value).toFixed(2) + " m"; };
  $("wheight").onchange = () => setWalk({ height: Number($("wheight").value) });
  $("wfloor").onchange = () => setWalk({ walk_floor: $("wfloor").checked });

  // ------------------------------------------------------------ resources
  const bars = $("cpubars");
  async function pollRes() {
    if (!token || document.visibilityState !== "visible") return;
    let r; try { r = await api("/api/resources", undefined, 1500); } catch (e) { return; }
    if (!r.ok || !r.data || r.data.pending) return;
    const d = r.data, t = d.temps_c || {}, hot = Math.max(0, ...Object.values(t));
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
  setInterval(pollRes, 2000);
})();
