"""The pipeline panels of the demo video: a column drawn right of the cinematic view (numpy + PIL, no Isaac).

    src = PanelSource(live)                              # live: isaac.ui.live.LiveSim (what the web page shows)
    column = src.column(640, 1080)                       # (1080, 640, 3) uint8: text strip, costmap, depth camera, RGB camera + detections

Contract: NO second perception path. Every picture comes from the same objects the page reads: the camera images, the colour-mapped depth and
the detector overlay are `LiveSim.snap["images"]`; the costmap is the runner's occupied cells (`navmap.sim_glue.sim_dynamic_cells`, the
costmap the planner replans on: the lidar (the sim's Mid-360, isaac/lidar_raycast.py, on Isaac Sim 5.1) plus the depth camera; without a lidar the panel is
labelled "costmap (depth camera)"); the lidar points under the costmap cells are the page's own cloud `snap["cloud"]["scan"]`, coloured by height band;
the path and the goal are the goal service's status (`live.nav.status()`); the texts are `snap["state"]`. Each is recomputed only when the
sensor frame number changes (10 Hz), not for every video frame. A missing source gives a dark panel with "no data", never an invented picture.
"""

from __future__ import annotations

import math

import numpy as np

FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
BG = (22, 24, 28)
TITLE_BG = (48, 52, 60)


def load_font(px: int, path: str | None = None):
    """PIL font: `path` or DejaVu / Liberation Bold if found, else PIL's default at that size."""
    from PIL import ImageFont

    for p in (path, *FONT_PATHS):
        if p:
            try:
                return ImageFont.truetype(p, px)
            except OSError:
                continue
    return ImageFont.load_default(px)


def fit_text(text: str, font, width_px: int) -> str:
    """`text` cut with an ellipsis so that it is at most `width_px` wide in `font`."""
    if font.getlength(text) <= width_px:
        return text
    while text and font.getlength(text + "...") > width_px:
        text = text[:-1]
    return text + "..."


def letterbox(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """`img` scaled to fit (width, height) keeping its aspect, centred on the panel background."""
    from PIL import Image

    h, w = img.shape[:2]
    k = min(width / w, height / h)
    nw, nh = max(1, int(w * k)), max(1, int(h * k))
    out = np.empty((height, width, 3), np.uint8)
    out[:] = BG
    small = np.asarray(Image.fromarray(np.ascontiguousarray(img[..., :3])).resize((nw, nh), Image.BILINEAR))
    y0, x0 = (height - nh) // 2, (width - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


# lidar points by height band (floor, low, body, overhead: isaac.ui.live.BANDS), colour-blind safe
BAND_COLOURS = ((64, 74, 88), (86, 180, 233), (240, 228, 66), (204, 121, 167))


def costmap_image(size: int, cells, pose, path=None, goal=None, half_m: float = 3.5, cell_m: float = 0.1, scan=None) -> np.ndarray:
    """Top-down robot-centred costmap, heading up: `cells` = occupied cells (x, y) in world metres, `pose` = (x, y, yaw), `path` = [(x, y)],
    `goal` = (x, y), `scan` = lidar points (N, 3) = world x, y in metres and the height band index, drawn under the cells.
    Range rings every metre, the robot a triangle at the centre. Returns (size, size, 3) uint8."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (size, size), BG)
    d = ImageDraw.Draw(im)
    s = size / (2.0 * half_m)                                   # px per metre
    px, py, yaw = pose if pose is not None else (0.0, 0.0, 0.0)
    c, sn = math.cos(yaw), math.sin(yaw)

    def to_px(x, y):                                            # world -> image: robot forward is image up
        dx, dy = x - px, y - py
        fx, fy = c * dx + sn * dy, -sn * dx + c * dy             # robot frame (forward, left)
        return size / 2.0 - fy * s, size / 2.0 - fx * s

    for k in range(1, int(half_m) + 1):
        r = k * s
        d.ellipse([size / 2 - r, size / 2 - r, size / 2 + r, size / 2 + r], outline=(52, 56, 64))
    half = max(1.0, cell_m * s / 2.0)
    if scan is not None and len(scan):
        a = np.asarray(scan, float)
        dx, dy = a[:, 0] - px, a[:, 1] - py
        u, v = size / 2.0 - (-sn * dx + c * dy) * s, size / 2.0 - (c * dx + sn * dy) * s
        band = np.clip(a[:, 2].astype(int), 0, len(BAND_COLOURS) - 1)
        for b in range(len(BAND_COLOURS)):                      # floor first: the higher bands are drawn over it
            for uu, vv in zip(u[band == b], v[band == b]):
                if 0 <= uu < size and 0 <= vv < size:
                    d.rectangle([uu - 1, vv - 1, uu + 1, vv + 1], fill=BAND_COLOURS[b])
    for x, y in cells or ():
        u, v = to_px(x, y)
        if -half <= u <= size + half and -half <= v <= size + half:
            d.rectangle([u - half, v - half, u + half, v + half], fill=(214, 60, 52))
    if path and len(path) >= 2:
        d.line([to_px(x, y) for x, y in path], fill=(60, 200, 230), width=3)
    if goal is not None:
        u, v = to_px(goal[0], goal[1])                          # a goal may carry a heading (x, y, yaw)
        d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(255, 214, 0), width=3)
    m = 0.25 * s
    d.polygon([(size / 2, size / 2 - 1.3 * m), (size / 2 - m, size / 2 + m), (size / 2 + m, size / 2 + m)], fill=(120, 230, 120))
    return np.asarray(im)


def titled(title: str, body: np.ndarray, width: int, height: int, font) -> np.ndarray:
    """A panel: a title bar over `body` letterboxed into the rest of the (height, width) area; body None = "no data"."""
    from PIL import Image, ImageDraw

    bar = font.size + 8
    out = np.empty((height, width, 3), np.uint8)
    out[:] = BG
    tb = Image.new("RGB", (width, bar), TITLE_BG)
    ImageDraw.Draw(tb).text((8, 3), fit_text(title, font, width - 16), font=font, fill=(240, 240, 240))
    out[:bar] = np.asarray(tb)
    if body is None:
        nd = Image.new("RGB", (width, height - bar), BG)
        ImageDraw.Draw(nd).text((12, 12), "no data", font=font, fill=(150, 150, 150))
        out[bar:] = np.asarray(nd)
    else:
        out[bar:] = letterbox(body, width, height - bar)
    return out


def text_strip(lines: list[str], width: int, height: int, font) -> np.ndarray:
    """The dark text strip: one fitted line per entry."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (width, height), (12, 13, 16))
    d = ImageDraw.Draw(im)
    lh = font.size + 6
    for i, s in enumerate(lines[: max(1, (height - 8) // lh)]):
        d.text((10, 6 + i * lh), fit_text(s, font, width - 20), font=font, fill=(235, 235, 235))
    return np.asarray(im)


def compose_column(width: int, height: int, lines: list[str], costmap, depth, rgb, font, strip_h: int = 150,
                   costmap_title: str = "costmap (depth camera), robot-centred, heading up") -> np.ndarray:
    """Text strip on top, then the costmap, the depth camera and the RGB camera with detections, equal heights. All inputs may be None."""
    ph = (height - strip_h) // 3
    parts = [text_strip(lines, width, strip_h, font),
             titled(costmap_title, costmap, width, ph, font),
             titled("depth camera (colour-mapped)", depth, width, ph, font),
             titled("RGB camera + detections", rgb, width, height - strip_h - 2 * ph, font)]
    return np.concatenate(parts, axis=0)


def state_lines(state: dict, goal_status: dict | None = None) -> list[str]:
    """The text strip from the page's state: operator sentence, safety layer label (stack.safety_status), supervisor / mode, task, detector."""
    task = state.get("task") or {}
    parser = state.get("parser") or {}
    det = state.get("detector") or {}
    tr = state.get("truth") or {}
    dets = (state.get("detections") or {}).get("d435") or []
    seen = ", ".join(sorted({d["label"] for d in dets})) or "-"
    nav = (goal_status or {}).get("state")
    return [f"command: {task.get('command') or '-'}   [{parser.get('mode', '-')} / {parser.get('source', '-')}]",
            f"safety: {(state.get('safety') or {}).get('label', '-')}   supervisor: {state.get('supervisor', '-')}   mode: {state.get('mode', '-')}",
            f"task: {task.get('state', '-')} / {task.get('phase', '-')}   {task.get('message') or ''}".rstrip(),
            f"nav: {nav or '-'}   body: {'FALLEN' if tr.get('fallen') else 'upright'}  pelvis z {tr.get('z', 0):.2f} m",
            f"detector: {det.get('name', '-')}   sees: {seen}"]


LIDAR_TITLE = "costmap (Livox MID-360 sim + depth) + lidar points by height"
DEPTH_TITLE = "costmap (depth camera), robot-centred, heading up"


class PanelSource:
    """Builds the column from a LiveSim. Two halves so that the drawing can run on another thread (the demo video's panel stream, isaac/replay.py):
    `gather()` takes the LiveSim's newest snapshot (by reference, in the simulator's main thread, ~free); `render(data, width, height)` does all the work
    (any thread, one at a time: the font is shared). `column()` is both, cached by the
    sensor frame number, for the live recorder."""

    def __init__(self, live, font_px: int = 17, costmap_cells=None):
        self.live, self.font = live, load_font(font_px)
        self._key = None
        self._column = None
        self._cache: dict = {}
        self._cells_old: list = []
        if costmap_cells is None:
            from humanoid_arc_bme.navmap.sim_glue import sim_dynamic_cells
            costmap_cells = sim_dynamic_cells(live)
        self._cells = costmap_cells

    def gather(self) -> dict:
        """The LiveSim's newest snapshot by reference, nothing computed (the snapshot's dicts are replaced, not edited, at each sensor frame; the image
        entries are arrays or closures over their own arrays). Cheap: the main thread only takes this."""
        snap = self.live.snap
        return {"state": snap.get("state") or {}, "images": snap.get("images") or {}, "scan": (snap.get("cloud") or {}).get("scan"), "frame": snap.get("frame")}

    _cost_px = 400

    def render(self, data: dict, width: int, height: int) -> np.ndarray:
        """Everything that costs: the colour-mapped / overlaid camera images, the costmap cells (under the loop lock, as the page's own threads do), the
        lidar points, the drawing. Any thread, one at a time (the font is shared)."""
        state, imgs = data["state"], data["images"]
        get = lambda k: (lambda v: v() if callable(v) else v)(imgs.get(k))            # noqa: E731
        nav = getattr(self.live, "nav", None)
        gs = nav.status() if nav is not None else None
        try:
            cells = self._cells()
        except Exception:                                                              # noqa: BLE001  (the loop lock is busy at a restart: the old picture stays)
            cells = self._cells_old
        self._cells_old = cells
        pose = state.get("pose")
        scan = data["scan"]                                                            # the page's lidar cloud: world cm [x, y, band, ...]
        scan = None if not scan else np.asarray(scan, float).reshape(-1, 3) * np.array([0.01, 0.01, 1.0])
        cm = None if pose is None else costmap_image(self._cost_px, cells, (pose["x"], pose["y"], pose["yaw"]), (gs or {}).get("path"), (gs or {}).get("goal"), scan=scan)
        title = LIDAR_TITLE if scan is not None else DEPTH_TITLE
        rgb = get("d435_sem") if "d435_sem" in imgs else get("d435_rgb")
        return compose_column(width, height, state_lines(state, gs), cm, get("d435_depth"), rgb, self.font, costmap_title=title)

    def column(self, width: int, height: int) -> np.ndarray:
        snap = self.live.snap
        key = (snap.get("frame"), (snap.get("state") or {}).get("task", {}).get("state"), (snap.get("state") or {}).get("supervisor"))
        if key != self._key:
            self._key = key
            self._cache = self.gather()
            self._column = None
        if self._column is None or self._column.shape[:2] != (height, width):          # composed once per sensor frame, not per video frame
            self._column = self.render(self._cache, width, height)
        return self._column
