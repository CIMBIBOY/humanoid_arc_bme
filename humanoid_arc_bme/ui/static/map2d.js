// The robot's map view (plain canvas, no library): the voxelized lidar map, the DLIO pose and trail, the live scan with what the obstacle
// guard sees, the costmap and click-to-goal. Loaded by app.js when the backend lists the "map2d" capability; `start(G)` gets the page's
// shared helpers. Nothing here can move the robot except "Send goal", which only LOADS a route: the robot still needs ARM.
export function start(G) {
  const { $, api } = G;
  // ------------------------------------------------------------ map: voxelized lidar, DLIO pose, trail, click-to-goal
  // The server sends a few thousand 10 cm voxels (odom frame) and the pose/trail; nothing here can move the robot except
  // "Send goal", which only LOADS a path: the robot still needs ARM and a held HOLD TO RUN / G key (release = stop).
  const mapEl = $("mapcv"), mctx = mapEl.getContext("2d");
  let mapData = null, mapPts = [], mapVoxel = 0.1, mapVersion = -1, mapCenter = [0, 0], mapGoal = null, mapHeading = null, pickHeading = false, mapBusy = false;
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
    if (mapData && mapData.person && pose) {                              // follow hand: where the lidar sees the person
      const [a, l] = mapData.person, c = Math.cos(pose.yaw), sn = Math.sin(pose.yaw);
      const x = pose.x + a * c - l * sn, y = pose.y + a * sn + l * c, at = proj(x, y, zf + 1.2), top = proj(x, y, zf + 1.42);
      line3([[pose.x, pose.y, zf + 0.04], [x, y, zf + 0.04], [x, y, zf + 1.2]], "#35d0ff", 2);
      if (at && top) {
        const r = Math.max(9, Math.hypot(top[0] - at[0], top[1] - at[1]));
        const g = mctx.createRadialGradient(at[0] - r / 3, at[1] - r / 3, r / 8, at[0], at[1], r);
        g.addColorStop(0, "#d8f6ff"); g.addColorStop(1, "#0a84b8");
        mctx.fillStyle = g; mctx.beginPath(); mctx.arc(at[0], at[1], r, 0, 2 * Math.PI); mctx.fill();
        mctx.fillStyle = "#ffffff"; mctx.font = "bold 18px sans-serif"; mctx.textAlign = "center";
        mctx.fillText(`YOU ${Math.hypot(a, l).toFixed(1)} m`, at[0], at[1] - r - 8); mctx.textAlign = "start";
      }
    }
    if (mapData && mapData.goal && mapData.goal.length > 1) line3(mapData.goal.map(([x, y]) => [x, y, zf + 0.05]), "#2fa86b", 3, [8, 6]);
    if (mapGoal && mapHeading !== null) {                                 // which way to face there: an arrow from the goal
      const tip = (r, a) => [mapGoal[0] + r * Math.cos(mapHeading + a), mapGoal[1] + r * Math.sin(mapHeading + a), zf + 0.05];
      line3([[mapGoal[0], mapGoal[1], zf + 0.05], tip(0.6, 0)], "#f0a35e", 3);
      line3([tip(0.42, 0.25), tip(0.6, 0), tip(0.42, -0.25)], "#f0a35e", 3);
    }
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
    if (!G.token || !G.has("lidar3d") || scanBusy || document.visibilityState !== "visible" || !$("scanon").checked) return;
    scanBusy = true;
    const r = await api("/api/lidar3d", undefined, 1500);
    if (r.ok && r.j) { scan = r.j; showScanInfo(); } else if (r.status === 404) { scan = null; $("scaninfo").textContent = "no lidar guard on this server (start serve with the lidar obstacle source)"; }
    scanBusy = false;
    drawMap();
  }
  setInterval(pollScan, 1000);
  const fmtD = (g) => (g && g.distance !== null && g.distance !== undefined ? g.distance.toFixed(2) + " m" : (scan && scan.stale ? "NO READING" : "clear"));
  function showScanInfo() {
    if (!scan || !scan.scan) { $("scaninfo").textContent = "no lidar scan yet"; return; }
    const z = scan.zone, ob = G.status && G.status.obstacle;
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
    const z0 = scan.zone, ob = G.status && G.status.obstacle, st = ob && ob.reason;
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
    if (!G.token || !G.has("costmap") || costBusy || !$("coston").checked || document.visibilityState !== "visible") return;
    costBusy = true;
    const r = await api("/api/costmap", undefined, 1500); costData = r.status === 200 ? r.j : null;
    costBusy = false;
  }
  setInterval(pollCost, 1000);
  async function pollMap() {
    if (!G.has("lidar_map")) { $("mapinfo").textContent = "(no map: start serve with --autonomy and DLIO / the lidar running)"; drawMap(); return; }
    if (!G.token || mapBusy || document.visibilityState !== "visible") return;
    mapBusy = true;
    {
      const r = await api("/api/map?since=" + mapVersion + ($("ptson").checked ? "" : "&pts=0"), undefined, 1500);
      if (r.status === 404) { $("mapinfo").textContent = "(no map: start serve with --autonomy and DLIO / the lidar running)"; mapData = null; }
      else if (r.ok && r.j) {
        mapData = r.j; mapVoxel = r.j.voxel;
        if (r.j.pts) { mapPts = r.j.pts; mapVersion = r.j.version; }
        const p = r.j.pose;
        $("mapinfo").textContent = p ? `pose ${p.x.toFixed(2)}, ${p.y.toFixed(2)} m  yaw ${(p.yaw * 180 / Math.PI).toFixed(0)} deg` +
          `  sigma ${p.sigma_m === null || p.sigma_m === undefined ? "?" : p.sigma_m.toFixed(2)} m  ${p.healthy ? "" : "UNHEALTHY  "}` +
          `fixes ${r.j.pose_fixes}  voxels ${r.j.voxels}` : "(waiting for the DLIO pose)";
        const ob = G.status && G.status.obstacle;                                // the stage that slows / stops EVERY drive mode
        if (ob) $("mapinfo").textContent += `  | obstacle: ${ob.reason}${ob.distance === null || ob.distance === undefined ? "" : " d=" + Number(ob.distance).toFixed(2) + " m"}` +
          `${ob.scale < 1 ? " SLOWED x" + Number(ob.scale).toFixed(2) : ""}${ob.warning ? "  [" + ob.warning + "]" : ""}`;
      }
    }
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
      if (g && pickHeading && mapGoal) {                    // this click says which way to face at the goal
        pickHeading = false;
        mapHeading = Math.atan2(g[1] - mapGoal[1], g[0] - mapGoal[0]);
        $("goaltxt").textContent = `${mapGoal[0].toFixed(2)}, ${mapGoal[1].toFixed(2)} m, facing ${(mapHeading * 180 / Math.PI).toFixed(0)}° (odom)`;
        $("goalmsg").textContent = "direction set: Send goal (another click places a new goal)"; $("goalmsg").className = "msg"; drawMap();
      } else if (g && Math.hypot(g[0] - cam.C[0], g[1] - cam.C[1]) < 40) {
        mapHeading = null; pickHeading = true;              // the next click is the direction to face
        $("goalmsg").textContent = "click again for the direction to face, or just Send goal"; $("goalmsg").className = "msg";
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
  $("ptson").onchange = () => { mapVersion = -1; drawMap(); };
  $("mapclear").onclick = async () => { const r = await api("/api/map/clear", {}); mapVersion = -1; mapPts = []; $("mapmsg").textContent = r.j && r.j.ok ? "map cleared" : "no map to clear"; };
  $("goalsend").onclick = async () => {
    if (!mapGoal) return;
    pickHeading = false;
    const r = await api("/api/goto", { goals: [mapGoal], heading: mapHeading }, 15000);    // planning a long route can take a while
    if (r.status === 0) {                                               // no answer: the server may still load it, so cancel
      const dropped = !!((await api("/api/goal/cancel", {})).j || {}).ok;   // STOP and disarm still drop the route
      $("goalmsg").textContent = dropped ? "no answer: goal cancelled, send it again" : "no answer and cancel NOT confirmed: press STOP, do not hold HOLD";
      $("goalmsg").className = "msg stopfail";
      return;
    }
    const ok = r.j && r.j.ok;
    $("goalmsg").textContent = ok ? "goal loaded: ARM; in Waypoints mode it then runs on its own (STOP, Space or Esc stop it)" : "refused: " + ((r.j && (r.j.reason || r.j.error)) || "no answer");
    $("goalmsg").className = "msg " + (ok ? "stopok" : "stopfail");
    if (ok) { $("goalcancel").disabled = false; G.setDriveMode("waypoints"); }
  };
  $("goalcancel").onclick = async () => {
    const r = await api("/api/goal/cancel", {});
    $("goalmsg").textContent = r.j && r.j.ok ? "goal cancelled" : "cancel failed"; $("goalcancel").disabled = true;
    mapGoal = null; mapHeading = null; pickHeading = false;
    $("goaltxt").textContent = "none"; $("goalsend").disabled = true; drawMap();
  };

  // the canvas fills the stage: its pixel size follows the element (the projection reads mapEl.width / height)
  function fit() { const r = mapEl.getBoundingClientRect(); if (r.width > 10 && r.height > 10) { mapEl.width = Math.round(r.width); mapEl.height = Math.round(r.height); drawMap(); } }
  new ResizeObserver(fit).observe(mapEl); fit();
  return {
    statusChanged(s) {
      $("goalstate").textContent = s.nav && s.nav.goal_path_points ? `route${s.nav.partial ? " (part of the way, the rest not mapped yet)" : ""}: ${s.nav.goal_stopped || s.nav.state}, replans ${s.nav.replans}` : "";
    },
  };
}
