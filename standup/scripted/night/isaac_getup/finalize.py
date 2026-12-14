"""finalize.py: write a plan as traj/<name>.npz + runner/layout_scripted_g1_<suffix>.yaml (copy of a template layout with the new sha256 pinned). Never overwrites existing files.
use from python: finalize(tr, 'getup_back_i1', template='layout_scripted_g1_back_v1.yaml', extra={'start_pose': 'prone'}, note='...')"""
import hashlib, re, sys
from pathlib import Path
sys.path.insert(0, "/home/satiadmin/isaacsim/wt_night_front/standup/scripted/night/isaac_getup")
import plan_lib as P
SC = Path("/home/satiadmin/isaacsim/wt_night_front/standup/scripted"); RUN = Path("/home/satiadmin/isaacsim/wt_night_front/standup/runner")

def finalize(tr, name, template="layout_scripted_g1_back_v1.yaml", extra=None, note="", floor_tilt=None, floor_tilt_retry=None):
    out = SC / "traj" / (name + ".npz")
    suffix = name.replace("getup_", "").replace("back_", "back_").replace("front_", "front_")
    lay_path = RUN / ("layout_scripted_g1_" + suffix + ".yaml")
    if out.exists() or lay_path.exists():
        raise FileExistsError(f"{out} or {lay_path} exists: choose a new name")
    probs = P.save(tr, str(out))
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    lay = (RUN / template).read_text()
    old = re.search(r"traj_sha256: ([0-9a-f]{64})", lay).group(1)
    lay = lay.replace(old, sha)
    lay = re.sub(r"# sha256 of scripted/traj/[^\n]*", f"# sha256 of scripted/traj/{name}.npz (Isaac-tuned, night/isaac_getup). {note}", lay, count=1)
    if extra:
        add = "".join(f"  {k}: {v}\n" for k, v in extra.items())
        lay = lay.replace("  traj_sha256:", add + "  traj_sha256:", 1) if False else re.sub(r"(  traj_sha256: [0-9a-f]{64}\n)", r"\1" + add.replace("\\", "\\\\"), lay, count=1)
    if floor_tilt is not None:
        lay = re.sub(r"floor_tilt_max_deg: [0-9.]+", f"floor_tilt_max_deg: {floor_tilt}", lay)
    if floor_tilt_retry is not None:
        lay = re.sub(r"floor_tilt_max_retry_deg: [0-9.]+", f"floor_tilt_max_retry_deg: {floor_tilt_retry}", lay)
    lay_path.write_text(lay)
    return {"plan": str(out), "layout": str(lay_path), "sha256": sha, "problems": probs}
