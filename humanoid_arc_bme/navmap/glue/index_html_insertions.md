# index.html insertions for click-to-go (request S-3). INSERTIONS ONLY. For the sim engineer.

Target: `humanoid_arc_bme/isaac/ui/static/index.html` (837 lines when this was written; already uncommitted-modified in the working tree, so T5.1 is measured
against a snapshot, not git HEAD). The main script is `<script type="module">`: its names (`scene canvas pick floorPoint ray layers tool mode TOOLHINT lineObj setLine
api toast down controls S esc`) are module-scoped, NOT globals, so the nav block goes INSIDE that script, not in a second module.

## Fast path (recommended)
    cd humanoid_arc_bme/navmap/glue
    python apply_index_insertions.py ../../isaac/ui/static/index.html            # dry run: checks the 4 anchors, prints "N lines added, 0 removed"
    python apply_index_insertions.py ../../isaac/ui/static/index.html --write    # writes index.html.pre_nav + .sha256 snapshot, inserts, refuses if any line would change
The script refuses (writes nothing) if an anchor is missing or not unique, or if the file already contains "navmap glue". Tested on a copy of the
current file: 93 lines added, 0 removed.

## Manual path (four pastes; each file in this folder is one paste)
| # | file | where | what |
|---|---|---|---|
| A | `nav_tools_markup.html` | inside `<div class="glass seg" id="toolseg">`, after the `data-tool="door"` button, before that `</div>` (just above `<div class="glass" id="toolhint">`) | buttons `data-tool="navgoal"` "Go to (map)" and `data-tool="navpose"` "Set pose" (static markup: `setTool` handlers bind once at load, l.714) |
| B | `nav_layers_markup.html` | inside `#layers .seg`, after the `data-layer="ceiling"` button | buttons `data-layer="trav"` "Traversable", `data-layer="gpath"` "Planned route" (generic handler l.774 flips `layers[k]` and the `on` class; our poll applies `.visible`) |
| C | `nav_bar_markup.html` | inside `#tools`, after the `#pathbar` div | the confirm bar `#navbar` (route length, legs, unseen-floor %, relaxation text, Go / Cancel) |
| D | `nav_script.js` | immediately before the line `// ===... start` (after the layers/views code, still inside the module script) | `layers.trav/gpath`, `TOOLHINT.navgoal/navpose`, `travMesh` (InstancedMesh, 0.10 m tiles at floor_z + 0.012), `gpathLine` (existing `lineObj`/`setLine`), second `pointerdown`/`pointerup` listeners, status poll, its own auto-run latch |

Delete the first `<!-- ... -->` comment line of each markup file when pasting by hand (the script does it).

## What the block does (read it before pasting)
- Colours of the trav overlay: green = floor a ray/depth saw; **grey = floor never seen (CARVED, allowed under floor_policy carved_ok, costs 3x)**; yellow ramp;
  dark red obstacle; red step/stair/drop/steep/raised (refused). UNKNOWN (no ray crossed) is not drawn and is never walkable.
- Click: second `pointerup` listener (the existing one ignores unknown tools). Same `down` drag test (> 5 px = orbit). Raycast against `travMesh` first
  (gives the floor z), else `floorPoint()` with z 0. POST `/nav/goal {x,y,z}`; refusal reasons are shown as a toast. On accept the route is drawn and `#navbar` shows
  length, legs, goal tolerance, % unseen floor, the relaxation text and the re-plan limits; **pressing Go is the one Confirm** (`accept_relaxations` = true only
  when relaxations are shown).
- Latch: Go arms if needed, sets `mode = "ros"`, POSTs `/nav/confirm`, then sets `#latch` itself. `autoRun` stays `null`, so the existing `endAutoRun` (which ends a
  run 2.5 s after it starts, watching the runtime follower's `s.nav`) never touches this run. The block clears the latch when `/nav/state` reaches
  SUCCEEDED / FAILED / STOPPED. STOP / Esc / Space call the existing `stop()` (clears the latch, posts `/api/stop`); the goal service sees that as an operator
  STOP and revokes the Confirm.
- Set pose: press on the robot's position, drag toward its heading, release: POST `/nav/reloc {x,y,yaw}`. It disables `controls` for that gesture.
- Nothing above the insertion point is edited; no existing function is wrapped. Calls: `/nav/state` 2 Hz, `/nav/layers` 2 s until loaded then every 20 s (map is static).
- Global-map voxel points (`gmap` layer of the spec) are NOT included: there is no voxel endpoint (only the trav layers).

## Needs from the server (S-1)
`/nav/*` mounted with the same bearer token (the page's `api()` sends it): `GET state, layers`, `POST goal, confirm, cancel, reloc`.

## Check (T5.1)
    python apply_index_insertions.py ... --write   # does it for you
    diff <(sort index.html.pre_nav) ... | grep '^<'        # must print nothing; or: diff index.html.pre_nav index.html | grep -c '^<'  -> 0
Record the snapshot sha256 from `index.html.pre_nav.sha256`.

## Not verified
No browser engine here: the JS was NOT executed (no node, no playwright browser). Only the anchor/addition logic was tested. First thing to do after pasting:
open the page, confirm no console error, the two toolbar buttons and the two layer toggles show, `Go to (map)` click -> toast or route.
