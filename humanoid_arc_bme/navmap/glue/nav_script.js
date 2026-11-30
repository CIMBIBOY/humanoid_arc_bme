// navmap glue (click-to-go): see navmap/glue/index_html_insertions.md
// =================================================================== click-to-go on the saved map (navmap glue; INSERTION ONLY)
// INSERT AS ONE BLOCK just before the line "// =================================================================== start" (inside the main <script type="module">:
// the module-scoped names scene, canvas, pick, floorPoint, layers, TOOLHINT, tool, mode, lineObj, setLine, api, toast, down, controls are NOT globals).
// Nothing above is changed: the 3D rendering code, the "goal"/"path" tools and endAutoRun stay as they are.
layers.trav = true; layers.gpath = true;
TOOLHINT.navgoal = "<b>Go to (map)</b> · click where the robot can stand on the saved map; the route is drawn, then press <b>Go</b>. It re-plans a few times by itself if blocked. STOP, Esc or Space stop it.";
TOOLHINT.navpose = "<b>Set pose</b> · press on the robot's position on the map and drag toward the way it faces, then release.";
const NAV = { run: false, plan: null, seenRunning: false, lay: null, poseDown: null };
const NAV_COL = { floor: 0x3ecf8e, carved: 0x8b96a5, ramp: 0xf2b441, obstacle: 0x7a3b3b, step: 0xf2555a, stair: 0xf2555a, drop: 0xf2555a, steep: 0xf2555a, raised: 0xf2555a };
const NAV_PRI = ["drop", "stair", "step", "steep", "raised", "obstacle", "ramp", "carved", "floor"];            // worst class wins when cells are merged
const travMesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.1, 0.1), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.55, depthWrite: false }), 60000);
travMesh.count = 0; travMesh.frustumCulled = false; travMesh.renderOrder = 1; scene.add(travMesh);
const gpathLine = lineObj(0x3ecf8e, 0.95, 0.06);
function navDecode(rle) { const out = []; for (let i = 0; i < rle.length; i += 2) for (let k = 0; k < rle[i + 1]; k++) out.push(rle[i]); return out; }
async function navPullLayers() {
  const r = await api("/nav/layers", undefined, 4000); if (!r.ok || !r.j || !r.j.loaded) return;
  const j = r.j, w = j.w, h = j.h, cls = navDecode(j.cls_rle), fz = j.floor_z_mm_rle ? navDecode(j.floor_z_mm_rle) : null;
  const names = j.legend, rank = {}; NAV_PRI.forEach((n, i) => rank[n] = i);
  const stride = Math.max(1, Math.round(0.1 / j.res)), m = new THREE.Matrix4(), col = new THREE.Color(); let n = 0;
  for (let y0 = 0; y0 < h && n < 60000; y0 += stride) for (let x0 = 0; x0 < w && n < 60000; x0 += stride) {
    let best = null, z = 0;
    for (let dy = 0; dy < stride && y0 + dy < h; dy++) for (let dx = 0; dx < stride && x0 + dx < w; dx++) {
      const i = (y0 + dy) * w + x0 + dx, nm = names[cls[i]]; if (!(nm in rank)) continue;       // unknown (never seen by a ray) is not drawn
      if (best === null || rank[nm] < rank[best]) best = nm; if (fz && fz[i] > -32768) z = fz[i] / 1000;
    }
    if (best === null) continue;
    m.makeTranslation(j.origin[0] + (x0 + stride / 2) * j.res, j.origin[1] + (y0 + stride / 2) * j.res, z + 0.012);
    travMesh.setMatrixAt(n, m); travMesh.setColorAt(n, col.setHex(NAV_COL[best])); n++;
  }
  travMesh.count = n; travMesh.instanceMatrix.needsUpdate = true; if (travMesh.instanceColor) travMesh.instanceColor.needsUpdate = true; NAV.lay = j;
}
setInterval(() => { if (layers.trav && !NAV.lay) navPullLayers(); }, 2000);
setInterval(() => { if (layers.trav) navPullLayers(); }, 20000);                                                    // the map is static while the robot stands; refresh slowly
function navBar(html, showButtons) { $("navbar").style.display = html ? "flex" : "none"; $("navinfo").innerHTML = html || ""; $("navgo").style.display = showButtons ? "" : "none"; }
function navEnd(st) {
  if (!NAV.run) return; NAV.run = false; $("latch").checked = false;                                           // our own latch: endAutoRun never sees this run (autoRun stays null)
  const ok = st.state === "SUCCEEDED"; $("armmsg").className = "msg" + (ok ? "" : " bad");
  $("armmsg").textContent = ok ? "Arrived. Hold to drive again." : "Go-to ended: " + st.state + (st.reason ? " (" + st.reason + ")" : "") + ". Hold to drive again."; toast($("armmsg").textContent, 5000);
}
async function navPoll() {
  travMesh.visible = layers.trav; gpathLine.visible = layers.gpath;
  const r = await api("/nav/state", undefined, 1500); if (!r.ok || !r.j) return; const st = r.j;
  if (st.path && st.path.length && ["PLANNED", "RUNNING"].includes(st.state)) setLine(gpathLine, st.path, 0.035); else if (!NAV.plan) setLine(gpathLine, [], 0.035);
  $("navstate").textContent = st.state === "RUNNING" ? `${st.state} · leg ${st.leg}/${st.legs} · replans ${st.replans}/${(st.limits || {}).max_replans}` : (st.state || "");
  if (st.state === "RUNNING") NAV.seenRunning = true;
  if (["SUCCEEDED", "FAILED", "STOPPED"].includes(st.state)) { if (NAV.seenRunning || NAV.run) { NAV.seenRunning = false; navEnd(st); navBar(`${st.state}${st.reason ? ": " + esc(st.reason) : ""}`, false); NAV.plan = null; setTimeout(() => { if (!NAV.run && !NAV.plan) navBar("", false); }, 8000); } }
}
setInterval(navPoll, 500);
$("navcancel").onclick = async () => { NAV.plan = null; NAV.run = false; $("latch").checked = false; await api("/nav/cancel", {}); navBar("", false); };
$("navgo").onclick = async () => {
  if (!NAV.plan) return; const p = NAV.plan;
  if (!(S && S.armed)) { const a = await api("/api/arm", {}); if (!(a.j && a.j.ok)) { toast("Not armed: " + ((a.j && (a.j.reason || a.j.error)) || "no answer"), 4500); return; } }
  mode = "ros";                                                                                                   // the gateway path: the executor Route, not the runtime follower
  const c = await api("/nav/confirm", { id: p.id, accept_relaxations: (p.relaxations || []).length > 0 }, 5000);
  if (c.j && c.j.started) { NAV.run = true; NAV.plan = null; $("latch").checked = true; navBar("Running on its own. STOP, Esc or Space stop it.", false);
    $("armmsg").className = "msg"; $("armmsg").textContent = "Running to the goal on its own (map route). STOP, Esc or Space stop it."; }
  else { toast("Not started: " + ((c.j && (c.j.reason || c.j.detail)) || "no answer"), 5000); }
};
function navTarget() {                                                                                           // the clicked point: our trav tiles first (gives the floor height), else the floor plane
  const hit = ray.intersectObject(travMesh, false)[0]; if (hit) return { x: hit.point.x, y: hit.point.y, z: Math.max(0, hit.point.z - 0.012) };
  const p = floorPoint(); return p ? { x: p.x, y: p.y, z: 0 } : null;
}
canvas.addEventListener("pointerdown", e => {                                                                      // a second listener: the existing one only records `down`
  if (tool !== "navpose" || e.button !== 0) return; pick(e); const p = navTarget(); if (p) { NAV.poseDown = p; controls.enabled = false; }
});
canvas.addEventListener("pointerup", async e => {                                                                  // a second listener: the existing one ignores unknown tools
  if (tool !== "navgoal" && tool !== "navpose") return; if (e.button !== 0) return;
  if (tool === "navpose") {
    controls.enabled = true; const a = NAV.poseDown; NAV.poseDown = null; if (!a) return; pick(e); const b = navTarget(); if (!b) return;
    const yaw = Math.hypot(b.x - a.x, b.y - a.y) < 0.15 ? 0 : Math.atan2(b.y - a.y, b.x - a.x);
    const r = await api("/nav/reloc", { x: a.x, y: a.y, yaw }, 8000); toast(r.j && r.j.accepted !== false ? "Pose set on the map." : "Pose refused: " + ((r.j && (r.j.reason || r.j.detail)) || "no answer"), 5000); return;
  }
  if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5 || !geomLoaded || NAV.run) return;          // a drag orbits, it does not click
  pick(e); const p = navTarget(); if (!p) return;
  const r = await api("/nav/goal", { x: +p.x.toFixed(3), y: +p.y.toFixed(3), z: +p.z.toFixed(3) }, 6000), j = r.j;
  if (!j || !j.accepted) { NAV.plan = null; navBar(""); toast("Goal refused: " + ((j && (j.reason || j.detail)) || "no answer"), 5000); return; }
  NAV.plan = j; setLine(gpathLine, j.path, 0.035);
  navBar(`Route ${j.length_m.toFixed(1)} m, ${j.legs} legs · goal tolerance ${j.goal_tolerance_m} m · <b>${Math.round(j.unseen_frac * 100)} %</b> of it over floor the robot never saw`
    + (j.relaxations.length ? "<br>" + j.relaxations.map(esc).join("<br>") + "<br>Pressing Go accepts this." : "")
    + `<br>Up to ${j.limits.max_replans} automatic re-plans toward this same goal, at most ${j.limits.distance_cap_m} m walked and ${j.limits.deadline_s} s, all under this one Go.`, true);
});
