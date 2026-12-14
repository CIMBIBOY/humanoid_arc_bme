// The simulator's 3D view (three.js, the pinned copy the Isaac UI server serves under /vendor/three, resolved by the import map it adds to
// the page): the house and the robot as meshes, camera depth and lidar points, the safety gate, goal / path / door tools and click-to-go on
// the saved map. Loaded by app.js only when the backend lists the "view3d" capability; `start(G)` gets the page's shared helpers and state.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export function start(G) {
  const { $, api, bin, toast, esc, single } = G;
  let tool = "look", hovered = null;
  const layers = { points: true, lidarScan: true, lidar: true, belief: true, trail: true, walls: true, ceiling: false, gate: true, trav: true, gpath: true };
  const canvas = $("gl");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.localClippingEnabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1b2027);
  scene.fog = new THREE.Fog(0x1b2027, 18, 45);
  THREE.Object3D.DEFAULT_UP.set(0, 0, 1);                                // the simulator is Z-up
  const camera = new THREE.PerspectiveCamera(50, 1, 0.03, 200);
  camera.up.set(0, 0, 1); camera.position.set(-3, -3, 4);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.1; controls.maxPolarAngle = Math.PI * 0.495; controls.screenSpacePanning = false;
  scene.add(new THREE.HemisphereLight(0xdfe8f5, 0x3a3226, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(4, -6, 10); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.03;
  Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 0.5, far: 30 });
  scene.add(sun, sun.target);

  // ground outside the house and a subtle grid
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshStandardMaterial({ color: 0x232932, roughness: 1 }));
  ground.position.z = -0.012; ground.receiveShadow = true; scene.add(ground);
  const grid = new THREE.GridHelper(60, 60, 0x323b47, 0x2a313b); grid.rotation.x = Math.PI / 2; grid.position.z = -0.008; scene.add(grid);

  const WALL_CUT = 0.6;                                                 // metres: walls, doors and windows are cut here so the rooms stay visible
  const wallCut = new THREE.Plane(new THREE.Vector3(0, 0, -1), WALL_CUT);
  const MAT = {
    robot:   new THREE.MeshStandardMaterial({ color: 0xe4e6ea, roughness: 0.45, metalness: 0.15 }),
    floor:   new THREE.MeshStandardMaterial({ color: 0xb79f82, roughness: 0.85 }),
    wall:    new THREE.MeshStandardMaterial({ color: 0xe9e5de, roughness: 0.9, clippingPlanes: [wallCut], clipShadows: true, side: THREE.DoubleSide }),
    ceiling: new THREE.MeshStandardMaterial({ color: 0xf2f0ec, roughness: 0.95, transparent: true, opacity: 0.35, depthWrite: false }),
    door:    new THREE.MeshStandardMaterial({ color: 0x9a6b43, roughness: 0.6, clippingPlanes: [wallCut], clipShadows: true }),
    window:  new THREE.MeshStandardMaterial({ color: 0x9cc8f0, roughness: 0.1, metalness: 0.1, transparent: true, opacity: 0.35, clippingPlanes: [wallCut] }),
    other:   new THREE.MeshStandardMaterial({ color: 0x8e9aab, roughness: 0.7 }),
  };
  const doorHover = new THREE.MeshStandardMaterial({ color: 0xd99a5c, roughness: 0.5, emissive: 0x5b3210, clippingPlanes: [wallCut] });

  let bodies = [], bodyNames = [], floorMeshes = [], doorPanels = [], robotRoot = null, geomLoaded = false;
  async function loadGeometry() {
    const r = await bin("/api/geometry.bin", 30000);
    if (!r) { $("loading").textContent = "Could not load the scene geometry, retrying…"; setTimeout(loadGeometry, 3000); return; }
    const dv = new DataView(r.buf), hl = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(r.buf, 4, hl))), base = 4 + hl;
    bodyNames = head.bodies;
    bodies = bodyNames.map(name => { const g = new THREE.Group(); g.name = name; g.visible = false; scene.add(g); return g; });
    const statics = new THREE.Group(); scene.add(statics);
    for (const p of head.parts) {
      const pos = new Float32Array(r.buf, base + p.points[0], p.points[1] * 3);
      const idx = new Uint32Array(r.buf, base + p.triangles[0], p.triangles[1] * 3);
      const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals();
      const m = new THREE.Mesh(g, MAT[p.cls] || MAT.other);
      m.userData = { cls: p.cls, body: p.body };
      m.castShadow = p.cls === "robot" || p.cls === "door" || p.cls === "wall"; m.receiveShadow = p.cls !== "window" && p.cls !== "ceiling";
      if (p.cls === "ceiling") m.visible = false;
      if (p.cls === "floor") floorMeshes.push(m);
      if (p.cls === "door" && p.body >= 0) { const id = (bodyNames[p.body].match(/obj_\d+/) || [""])[0]; m.userData.door = id; doorPanels.push(m); }
      (p.body >= 0 ? bodies[p.body] : statics).add(m);
    }
    const pel = bodyNames.findIndex(n => n.endsWith("/pelvis")); robotRoot = pel >= 0 ? bodies[pel] : null;
    geomLoaded = true; $("loading").style.display = "none";
    frameHouse();
  }

  // body poses: polled at 20 Hz, eased toward on every rendered frame
  let target = [];
  async function pullPoses() {
    if (!geomLoaded) return;
    const r = await api("/api/poses", undefined, 800); if (!r.ok || !r.j) return;
    target = r.j.bodies; overlayState(r.j);
  }
  setInterval(single(pullPoses), 50);
  const _q = new THREE.Quaternion(), _v = new THREE.Vector3();
  function applyPoses(alpha) {
    for (let i = 0; i < bodies.length; i++) {
      const t = target[i]; if (!t) continue; const b = bodies[i];
      _v.set(t[0], t[1], t[2]); _q.set(t[4], t[5], t[6], t[3]);
      if (!b.visible) { b.position.copy(_v); b.quaternion.copy(_q); b.visible = true; } else { b.position.lerp(_v, alpha); b.quaternion.slerp(_q, alpha); }
    }
  }

  // camera depth points
  const MAXPTS = 60000, CEIL_MM = 2200;
  const TINT = [[1.0, 0.62, 0.25], [0.3, 0.78, 1.0], [0.45, 1.0, 0.55]];   // D435 orange, head camera blue, lidar green
  function cloud(opacity) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAXPTS * 3), 3)); g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(MAXPTS * 3), 3)); g.setDrawRange(0, 0);
    const p = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.02, vertexColors: true, sizeAttenuation: true, transparent: true, opacity, depthWrite: opacity > 0.5 }));
    p.frustumCulled = false; scene.add(p); return p;
  }
  const ptsLow = cloud(0.95), ptsHigh = cloud(0.95);                  // below and above the wall cut: the part above is faint while walls are cut
  const pts = new THREE.Group(); pts.add(ptsLow, ptsHigh); scene.add(pts);
  let ptsFrame = null;
  async function pullPoints() {
    if (!layers.points || !geomLoaded) return;
    const r = await bin("/api/points.bin", 1500); if (!r || r.frame === ptsFrame) return; ptsFrame = r.frame;
    const total = new DataView(r.buf).getUint32(0, true), n = Math.min(total, MAXPTS);
    const xyz = new Int16Array(r.buf, 4, total * 3), col = new Uint8Array(r.buf, 4 + total * 6, total * 4);
    const cut = wallCut.constant * 1000, cnt = [0, 0], clouds = [ptsLow, ptsHigh];
    for (let i = 0; i < n; i++) {
      if (col[4 * i + 3] === 2 && !layers.lidarScan) continue;
      if (xyz[3 * i + 2] > CEIL_MM && !layers.ceiling) continue;      // ceiling returns fill the sky like snow; shown with the ceiling
      if (layers.walls && xyz[3 * i + 2] > cut) continue;              // returns from the part of a wall that is cut away would float in the air
      const k = xyz[3 * i + 2] > cut ? 1 : 0, j = cnt[k]++, g = clouds[k].geometry, P = g.attributes.position.array, C = g.attributes.color.array;
      P[3 * j] = xyz[3 * i] / 1000; P[3 * j + 1] = xyz[3 * i + 1] / 1000; P[3 * j + 2] = xyz[3 * i + 2] / 1000;
      const src = col[4 * i + 3], tint = TINT[src] || TINT[0];             // which sensor saw it, shaded by the brightness it saw
      const lum = 0.35 + 0.65 * (0.3 * col[4 * i] + 0.59 * col[4 * i + 1] + 0.11 * col[4 * i + 2]) / 255;
      C[3 * j] = tint[0] * lum; C[3 * j + 1] = tint[1] * lum; C[3 * j + 2] = tint[2] * lum;
    }
    clouds.forEach((c, k) => { const g = c.geometry; g.attributes.position.needsUpdate = true; g.attributes.color.needsUpdate = true; g.setDrawRange(0, cnt[k]); });
    ptsHigh.material.opacity = layers.walls ? 0.22 : 0.95; ptsHigh.material.depthWrite = !layers.walls;
  }
  setInterval(single(pullPoints), 250);

  // lidar map (what the robot built with its ESTIMATED pose): voxels as small boxes, coloured by height band
  // the map is the robot's 2D belief: voxels drawn as flat tiles on the floor, coloured by the height band they were seen in
  const LIDAR_COL = [0x5d7a9a, 0x2fb7a8, 0xf08a24, 0xa074e0], LIDAR_Z = [0.018, 0.021, 0.024, 0.027];   // bands: floor, low, body, overhead
  const lidarMesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.085, 0.085), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.6, depthWrite: false }), 12000);
  lidarMesh.count = 0; lidarMesh.frustumCulled = false; scene.add(lidarMesh);
  async function pullLidar() {
    if (!layers.lidar || !geomLoaded) return;
    const r = await api("/api/map", undefined, 2500); if (!r.ok || !r.j) return;
    const c = r.j.cells, m = new THREE.Matrix4(), col = new THREE.Color(); let n = 0;
    for (let i = 0; i < c.length && n < 12000; i += 3) {
      if (c[i + 2] === 3) continue;                                     // the overhead band (above the robot) only clutters the view
      m.makeTranslation(c[i] / 100, c[i + 1] / 100, LIDAR_Z[c[i + 2]]); lidarMesh.setMatrixAt(n, m); lidarMesh.setColorAt(n, col.setHex(LIDAR_COL[c[i + 2]])); n++;
    }
    lidarMesh.count = n; lidarMesh.instanceMatrix.needsUpdate = true; if (lidarMesh.instanceColor) lidarMesh.instanceColor.needsUpdate = true;
  }
  setInterval(single(pullLidar), 1000);

  // safety gate: what the obstacle guard flagged (world cm from /api/guard), plus its corridor
  function gateCloud(color, size, opacity) {
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    const p = new THREE.Points(g, new THREE.PointsMaterial({ color, size, sizeAttenuation: true, transparent: true, opacity, depthWrite: false }));
    p.frustumCulled = false; p.renderOrder = 3; scene.add(p); return p;
  }
  const gScan = gateCloud(0x6aa8ff, 0.025, 0.55), gOwn = gateCloud(0x8a93a0, 0.03, 0.7), gCells = gateCloud(0xf08a24, 0.07, 0.9), gHits = gateCloud(0xff3b3b, 0.12, 1.0);
  const gBox = new THREE.LineLoop(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x3ecf8e, transparent: true, opacity: 0.9 }));
  gBox.frustumCulled = false; gBox.renderOrder = 3; scene.add(gBox);
  function setCloud(c, cm, zfix) {
    const n = Math.floor((cm || []).length / 3), a = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { a[3 * i] = cm[3 * i] / 100; a[3 * i + 1] = cm[3 * i + 1] / 100; a[3 * i + 2] = zfix === undefined ? cm[3 * i + 2] / 100 : zfix; }
    c.geometry.dispose(); c.geometry = new THREE.BufferGeometry(); c.geometry.setAttribute("position", new THREE.BufferAttribute(a, 3));
  }
  async function pullGuard() {
    const on = layers.gate && geomLoaded; [gScan, gOwn, gCells, gHits, gBox].forEach(o => o.visible = on);
    if (!on) return;
    const r = await api("/api/guard", undefined, 1500); if (!r.ok || !r.j || !r.j.available) { [gScan, gOwn, gCells, gHits].forEach(c => setCloud(c, [])); gBox.visible = false; return; }
    const j = r.j; setCloud(gScan, j.points); setCloud(gOwn, j.own); setCloud(gCells, j.cells); setCloud(gHits, j.hits);
    const p = j.pose, z = j.zone || {};
    if (p && z.half_width) {                                          // the corridor ahead of the robot (body frame x forward) in world coordinates
      const hw = z.half_width, L = z.max_range || 3, c = Math.cos(p.yaw), s = Math.sin(p.yaw), q = [[0, -hw], [L, -hw], [L, hw], [0, hw]];
      const a = []; q.forEach(([x, y]) => a.push(p.x + c * x - s * y, p.y + s * x + c * y, 0.05));
      gBox.geometry.dispose(); gBox.geometry = new THREE.BufferGeometry(); gBox.geometry.setAttribute("position", new THREE.Float32BufferAttribute(a, 3));
      const blocked = G.S && G.S.stage && G.S.stage.scale !== null && G.S.stage.scale < 1; gBox.material.color.setHex(blocked ? 0xff5a4a : 0x3ecf8e);
    }
  }
  setInterval(single(pullGuard), 400);

  // markers: estimated pose, goal, path, trail
  const belief = new THREE.Group();
  { const ring = new THREE.Mesh(new THREE.RingGeometry(0.32, 0.36, 48), new THREE.MeshBasicMaterial({ color: 0x5b9dff, transparent: true, opacity: 0.9, depthWrite: false }));
    const s = new THREE.Shape(); s.moveTo(0.52, 0); s.lineTo(0.38, 0.07); s.lineTo(0.38, -0.07); s.closePath();
    const tip = new THREE.Mesh(new THREE.ShapeGeometry(s), ring.material); belief.add(ring, tip); belief.position.z = 0.012; belief.visible = false; scene.add(belief); }
  const goalMark = new THREE.Group();
  { const m = new THREE.MeshBasicMaterial({ color: 0xffcf4a, transparent: true, opacity: 0.95, depthWrite: false });
    goalMark.add(new THREE.Mesh(new THREE.RingGeometry(0.16, 0.2, 40), m), new THREE.Mesh(new THREE.CircleGeometry(0.05, 20), m));
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.6), m); pole.rotation.x = Math.PI / 2; pole.position.z = 0.3; goalMark.add(pole);
    goalMark.position.z = 0.014; goalMark.visible = false; scene.add(goalMark); }
  // paths are flat ribbons on the floor (WebGL lines are one pixel wide whatever is asked)
  function lineObj(color, opacity, width) { const l = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide }));
    l.userData.width = width; l.frustumCulled = false; l.renderOrder = 2; scene.add(l); return l; }
  const sentPath = lineObj(0xffcf4a, 0.95, 0.05), draftPath = lineObj(0xffffff, 0.85, 0.035), trail = lineObj(0x5b9dff, 0.5, 0.03);
  const draftDots = new THREE.Group(); scene.add(draftDots);
  function setLine(l, pts2, z) {
    const w = l.userData.width / 2, pos = [], idx = [];
    for (let i = 0; i + 1 < pts2.length; i++) {
      const [x0, y0] = pts2[i], [x1, y1] = pts2[i + 1], dx = x1 - x0, dy = y1 - y0, n = Math.hypot(dx, dy); if (n < 1e-4) continue;
      const ox = -dy / n * w, oy = dx / n * w, k = pos.length / 3;
      pos.push(x0 + ox, y0 + oy, z, x0 - ox, y0 - oy, z, x1 + ox, y1 + oy, z, x1 - ox, y1 - oy, z); idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
    }
    l.geometry.dispose(); l.geometry = new THREE.BufferGeometry(); l.geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); l.geometry.setIndex(idx);
  }
  function overlayState(j) {
    const p = j.pose;
    belief.visible = layers.belief && !!p;
    if (p) { belief.position.x = p.x; belief.position.y = p.y; belief.rotation.z = p.yaw; belief.children.forEach(c => c.material.color.setHex(p.healthy ? 0x5b9dff : 0xf2555a)); }
    goalMark.visible = !!j.goal; if (j.goal) { goalMark.position.x = j.goal.x; goalMark.position.y = j.goal.y; }
    const wp = j.waypoints || []; sentPath.visible = wp.length > 0;
    if (wp.length && p) setLine(sentPath, [[p.x, p.y], ...wp], 0.02);
  }
  async function pullTrail() {
    if (!layers.trail || !geomLoaded) return; const r = await api("/api/cloud", undefined, 1500); if (!r.ok || !r.j) return;
    const t = r.j.trail || [], pts2 = []; for (let i = 0; i < t.length; i += 2) pts2.push([t[i], t[i + 1]]); setLine(trail, pts2, 0.016);
    if (G.plan) G.plan.lidar = (r.j.points_in_frame || 0) > 0;
  }
  setInterval(single(pullTrail), 1000);

  // =================================================================== tools: look, go to, path, doors
  const TOOLHINT = {
    look: "<b>Look</b> · drag to orbit, right-drag to pan, scroll to zoom.",
    goal: "<b>Go to</b> · click the floor: the robot arms and walks there by itself. STOP, Esc or Space stop it.",
    path: "<b>Path</b> · click the floor for each point, then Send path. The robot arms and walks through them in order. STOP, Esc or Space stop it.",
    door: "<b>Doors</b> · click a door to open or close it. Simulation tool: the robot does not open doors itself yet.",
  };
  function setTool(t) {
    tool = t; document.querySelectorAll("#toolseg button").forEach(b => b.classList.toggle("on", b.dataset.tool === t));
    $("toolhint").innerHTML = TOOLHINT[t]; $("pathbar").classList.toggle("on", t === "path"); canvas.style.cursor = t === "look" ? "grab" : "crosshair";
    hoverDoor(null);
  }
  document.querySelectorAll("#toolseg button").forEach(b => b.onclick = () => setTool(b.dataset.tool));
  setTool("look");

  let draft = [];
  function drawDraft() {
    $("pathcount").textContent = draft.length + (draft.length === 1 ? " point" : " points");
    draftDots.clear(); const m = new THREE.MeshBasicMaterial({ color: 0xffffff, depthWrite: false }), ring = new THREE.MeshBasicMaterial({ color: 0x1b2027, depthWrite: false });
    draft.forEach((p, i) => { const d = new THREE.Mesh(new THREE.CircleGeometry(0.075, 24), m), c = new THREE.Mesh(new THREE.CircleGeometry(0.035, 16), ring);
      d.position.set(p[0], p[1], 0.022); c.position.set(p[0], p[1], 0.023); d.renderOrder = c.renderOrder = 3; draftDots.add(d, c); });
    const start = G.S && G.S.pose ? [[G.S.pose.x, G.S.pose.y]] : []; setLine(draftPath, draft.length ? [...start, ...draft] : [], 0.02);
  }
  function clearPath() { draft = []; drawDraft(); }
  $("pathundo").onclick = () => { draft.pop(); drawDraft(); };
  $("pathclear").onclick = clearPath;
  $("pathsend").onclick = async () => {
    if (!draft.length) { toast("Click the floor to add points first."); return; }
    G.mode = "waypoints"; const r = await api("/api/waypoints", { points: draft });
    if (r.j && r.j.ok) { toast(await G.runToGoal() ? "Path sent: the robot is walking it. STOP, Esc or Space stop it." : "Path sent. Arm, then hold to run.", 4500); clearPath(); } else { G.mode = "ros"; toast("Path refused: " + ((r.j && r.j.error) || "no answer"), 4500); }
  };

  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), floorPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
  function pick(e) { const r = canvas.getBoundingClientRect(); ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1); ray.setFromCamera(ndc, camera); }
  function doorAt() {                                                // the panel under the cursor, else the nearest door within 0.8 m of the floor point
    const hit = ray.intersectObjects(doorPanels, false)[0]; if (hit) return hit.object.userData.door;
    const p = floorPoint(); if (!p || !G.plan) return null;
    let best = null, bd = 0.8; for (const d of G.plan.doors) { const dd = Math.hypot(d.x - p.x, d.y - p.y); if (dd < bd) { bd = dd; best = d.id; } }
    return best;
  }
  function floorPoint() { const hit = ray.intersectObjects(floorMeshes, false)[0]; if (hit) return hit.point; const p = new THREE.Vector3(); return ray.ray.intersectPlane(floorPlane, p); }
  function hoverDoor(id) {
    if (hovered === id) return; hovered = id;
    doorPanels.forEach(m => m.material = m.userData.door === id ? doorHover : MAT.door);
    const hv = $("hover"); if (!id) { hv.style.display = "none"; return; }
    const d = (G.S && G.S.doors || []).find(x => x.id === id); hv.style.display = "block";
    hv.textContent = `Door ${id.replace("obj_", "#")} · ${d && d.angle_deg !== null ? (Math.abs(d.angle_deg) > 8 ? Math.abs(d.angle_deg).toFixed(0) + "° open · click to close" : "closed · click to open") : "click to open or close"}`;
  }
  let down = null;
  canvas.addEventListener("pointerdown", e => { down = { x: e.clientX, y: e.clientY }; if (tool === "look") canvas.style.cursor = "grabbing"; });
  canvas.addEventListener("pointermove", e => {
    if (tool !== "door" || !geomLoaded) return; pick(e);
    hoverDoor(doorAt());
    const hv = $("hover"); const r = $("stage").getBoundingClientRect(); hv.style.left = (e.clientX - r.left) + "px"; hv.style.top = (e.clientY - r.top) + "px";
  });
  canvas.addEventListener("pointerup", async e => {
    if (tool === "look") canvas.style.cursor = "grab";
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5 || e.button !== 0 || !geomLoaded) return;   // a drag orbits, it does not click
    pick(e);
    if (tool === "door") {
      const id = doorAt(); if (!id) return;
      const d = (G.S && G.S.doors || []).find(x => x.id === id);
      G.toggleDoor(id, !(d && Math.abs(d.angle_deg || 0) > 8)); hovered = null; $("hover").style.display = "none"; return;
    }
    const p = floorPoint(); if (!p) return;
    if (tool === "goal") {
      G.mode = "waypoints"; const a = await api("/api/goal", { x: p.x, y: p.y });
      if (a.j && a.j.ok) { toast(await G.runToGoal() ? "Goal sent: the robot is walking there. STOP, Esc or Space stop it." : "Goal sent. Arm, then hold to run.", 4500); } else { G.mode = "ros"; toast("Goal refused: " + ((a.j && a.j.error) || "no answer"), 4500); }
    } else if (tool === "path") { draft.push([+p.x.toFixed(3), +p.y.toFixed(3)]); drawDraft(); }
  });

  // =================================================================== layers and camera views
  document.querySelectorAll("[data-layer]").forEach(b => b.onclick = () => {
    const k = b.dataset.layer; layers[k] = !layers[k]; b.classList.toggle("on", layers[k]);
    pts.visible = layers.points; lidarMesh.visible = layers.lidar; trail.visible = layers.trail; belief.visible = layers.belief && belief.visible;
    wallCut.constant = layers.walls ? WALL_CUT : 100;
    scene.traverse(o => { if (o.userData && o.userData.cls === "ceiling") o.visible = layers.ceiling; });
  });
  let view = "follow";
  document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => { view = b.dataset.view; document.querySelectorAll("[data-view]").forEach(x => x.classList.toggle("on", x === b)); applyView(true); });
  let houseBox = new THREE.Box3(new THREE.Vector3(-3, -3, 0), new THREE.Vector3(3, 3, 2.5));
  function frameHouse() {
    houseBox = new THREE.Box3(); floorMeshes.forEach(m => houseBox.expandByObject(m)); if (houseBox.isEmpty()) houseBox.set(new THREE.Vector3(-3, -3, 0), new THREE.Vector3(3, 3, 2.5));
    const c = houseBox.getCenter(new THREE.Vector3()); sun.target.position.copy(c); sun.position.set(c.x + 4, c.y - 6, 10);
    applyView(true);
  }
  const _rp = new THREE.Vector3();
  function robotPos() { return robotRoot && robotRoot.visible ? robotRoot.getWorldPosition(_rp) : houseBox.getCenter(_rp); }
  function applyView(jump) {
    controls.enableRotate = view !== "top";
    if (view === "top") { const c = houseBox.getCenter(new THREE.Vector3()), s = houseBox.getSize(new THREE.Vector3()); controls.target.set(c.x, c.y, 0); camera.position.set(c.x, c.y - 0.01, Math.max(s.x, s.y) * 1.25 + 2); }
    else if (view === "follow" && jump) { const p = robotPos(); controls.target.set(p.x, p.y, 0.6); camera.position.set(p.x - 2.6, p.y - 2.6, 2.6); }
    else if (view === "free" && jump) { const c = houseBox.getCenter(new THREE.Vector3()), s = houseBox.getSize(new THREE.Vector3()); controls.target.set(c.x, c.y, 0.5); camera.position.set(c.x - s.x * 0.7, c.y - s.y * 1.1, Math.max(s.x, s.y) * 0.9); }
    controls.update();
  }
  const _last = new THREE.Vector3(), _fwd = new THREE.Vector3();
  function followStep() {
    if (!robotRoot || !robotRoot.visible) return;
    const p = robotPos();
    if (view === "follow") { _last.subVectors(p, controls.target); _last.z = 0; controls.target.add(_last.multiplyScalar(0.15)); controls.target.z = 0.6; camera.position.add(_last); }
    else if (view === "robot") {                                     // behind and above the robot's shoulder, looking where it walks
      _fwd.set(1, 0, 0).applyQuaternion(robotRoot.quaternion); _fwd.z = 0; _fwd.normalize();
      const want = new THREE.Vector3(p.x - _fwd.x * 2.2, p.y - _fwd.y * 2.2, 2.3);
      camera.position.lerp(want, 0.12); controls.target.lerp(new THREE.Vector3(p.x + _fwd.x * 2.0, p.y + _fwd.y * 2.0, 0.2), 0.12);
    }
  }
  controls.addEventListener("start", () => { if (view === "robot") { view = "follow"; document.querySelectorAll("[data-view]").forEach(x => x.classList.toggle("on", x.dataset.view === "follow")); } });

  function resize() { const r = $("stage").getBoundingClientRect(); renderer.setSize(r.width, r.height, false); camera.aspect = r.width / Math.max(1, r.height); camera.updateProjectionMatrix(); }
  new ResizeObserver(resize).observe($("stage")); resize();
  let tPrev = performance.now();
  renderer.setAnimationLoop(() => {
    const now = performance.now(), dt = Math.min(0.1, (now - tPrev) / 1000); tPrev = now;
    applyPoses(1 - Math.exp(-dt * 18));
    followStep(); controls.update(); renderer.render(scene, camera);
    if (tool === "path" && draft.length && G.S && G.S.pose) drawDraft.lastPose !== G.S.t && (drawDraft.lastPose = G.S.t, drawDraft());
  });

  // =================================================================== click-to-go on the saved map (navmap, /nav/*; only with the "navmap" capability)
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
    if (!G.has("navmap")) return;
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
  function navBar(html, showButtons) { $("navbar").style.display = html ? "flex" : "none"; $("navplan").innerHTML = html || ""; $("navgo").style.display = showButtons ? "" : "none"; }
  function navEnd(st) {
    if (!NAV.run) return; NAV.run = false; $("latch").checked = false;                                           // our own latch: endAutoRun never sees this run (autoRun stays null)
    const ok = st.state === "SUCCEEDED"; $("armmsg").className = "msg" + (ok ? "" : " bad");
    $("armmsg").textContent = ok ? "Arrived. Hold to drive again." : "Go-to ended: " + st.state + (st.reason ? " (" + st.reason + ")" : "") + ". Hold to drive again."; toast($("armmsg").textContent, 5000);
  }
  async function navPoll() {
    if (!G.has("navmap")) return;
    travMesh.visible = layers.trav; gpathLine.visible = layers.gpath;
    const r = await api("/nav/state", undefined, 1500); if (!r.ok || !r.j) return; const st = r.j;
    if (st.path && st.path.length && ["PLANNED", "RUNNING"].includes(st.state)) setLine(gpathLine, st.path, 0.035); else if (!NAV.plan) setLine(gpathLine, [], 0.035);
    $("navstate").textContent = st.state === "RUNNING" ? `${st.state} · leg ${st.leg}/${st.legs} · replans ${st.replans}/${(st.limits || {}).max_replans}` : (st.state || "");
    if (st.state === "RUNNING") NAV.seenRunning = true;
    if (["SUCCEEDED", "FAILED", "STOPPED"].includes(st.state)) { if (NAV.seenRunning || NAV.run) { NAV.seenRunning = false; navEnd(st); navBar(`${st.state}${st.reason ? ": " + esc(st.reason) : ""}`, false); NAV.plan = null; setTimeout(() => { if (!NAV.run && !NAV.plan) navBar("", false); }, 8000); } }
  }
  setInterval(single(navPoll), 500);
  $("navcancel").onclick = async () => { NAV.plan = null; NAV.run = false; $("latch").checked = false; await api("/nav/cancel", {}); navBar("", false); };
  $("navgo").onclick = async () => {
    if (!NAV.plan) return; const p = NAV.plan;
    if (!(G.S && G.S.armed)) { const a = await G.api("/api/arm", {}); if (!(a.j && a.j.ok)) { toast("Not armed: " + ((a.j && (a.j.reason || a.j.error)) || "no answer"), 4500); return; } }
    G.mode = "ros";                                                                                                   // the gateway path: the executor Route, not the runtime follower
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
    if (G.mode !== "ros") { G.mode = "ros"; await new Promise(res => setTimeout(res, 350)); }                                  // the map route needs input mode ros: a "Go to" / Path before left "waypoints"; let a heartbeat carry the change
    const r = await api("/nav/goal", { x: +p.x.toFixed(3), y: +p.y.toFixed(3), z: +p.z.toFixed(3) }, 6000), j = r.j;
    if (!j || !j.accepted) { NAV.plan = null; navBar(""); toast("Goal refused: " + ((j && (j.reason || j.detail)) || "no answer"), 5000); return; }
    NAV.plan = j; setLine(gpathLine, j.path, 0.035);
    navBar(`Route ${j.length_m.toFixed(1)} m, ${j.legs} legs · goal tolerance ${j.goal_tolerance_m} m · <b>${Math.round(j.unseen_frac * 100)} %</b> of it over floor the robot never saw`
      + (j.relaxations.length ? "<br>" + j.relaxations.map(esc).join("<br>") + "<br>Pressing Go accepts this." : "")
      + `<br>Up to ${j.limits.max_replans} automatic re-plans toward this same goal, at most ${j.limits.distance_cap_m} m walked and ${j.limits.deadline_s} s, all under this one Go.`, true);
  });

  loadGeometry();
  return { clearPath };
}
