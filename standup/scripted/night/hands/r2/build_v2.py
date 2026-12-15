"""Builds traj/getup_back_v2.npz = v1 + waist pitch 0.6 s earlier + stage-S arm edit (sit-up landing / tuck) + stage-R arm edit (squat / rise)
with COM compensation (ankle pitch) and balancer reference (com_b / e_ref) updated by the same delta. v1 is not touched.
python r2/build_v2.py S.json|none R.json|none OUT.npz [L.json]   (v2: S=r2/data/arm_s.json R=arm_r.json L=arm_l.json L2=arm_l2.json)"""
import sys, json, hashlib, re
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, planedit as PE, player_core as PC
from pathlib import Path
KN_S = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.6, 3.5, 5.0, 6.5, 8.5)
KN_L = (1.0, 1.3, 1.6, 1.9, 2.2, 2.6, 3.0, 3.8)
KN_R = (10.4, 11.4, 12.4, 13.4, 14.4, 15.4, 16.6, 17.8)
V1 = str(Path(__file__).resolve().parents[5] / 'standup/scripted/traj/getup_back_v1.npz')
def add_bump(P, l_json):
    x = np.array(json.load(open(l_json))['x']).reshape(len(KN_L) - 2, 3)
    t = PE.tvec(P); q = np.asarray(P['q_ref'], float).copy()
    for k, (jl, jr) in enumerate(((15, 22), (18, 25), (20, 27))):
        d = np.interp(t, np.array(KN_L), np.r_[0, x[:, k], 0]); q[:, jl] += d; q[:, jr] += d
    P = dict(P); P['q_ref'] = q
    return P


def build(s_json=None, r_json=None, waist_shift=0.6, comp=True, l_json=None, l2_json=None):
    B = PC.load_traj(V1)
    W = PE.waist_early(B, waist_shift) if waist_shift else dict(B)
    A = W
    if s_json: A = PE.arm_edit4(A, np.array(json.load(open(s_json))['x']).reshape(-1, 4), anchors=KN_S, ramp0=0.2)
    if r_json: A = PE.arm_edit2(A, np.array(json.load(open(r_json))['x']).reshape(-1, 3), anchors=KN_R, ramp0=9.5)
    if comp and (s_json or r_json):
        A, _ = PE.com_compensate(W, A, np.arange(462, len(A['q_ref'])))
        A = PE.recalib_delta(W, A)
    if l_json: A = add_bump(A, l_json)
    if l2_json: A = add_bump(A, l2_json)      # second landing bump, trained on top of the first (E2/E3-asymmetry sit-ups)
    return A
if __name__ == '__main__':
    s = None if sys.argv[1] == 'none' else sys.argv[1]; r = None if sys.argv[2] == 'none' else sys.argv[2]; out = sys.argv[3]
    l = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4].endswith('.json') else None
    l2 = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5].endswith('.json') else None
    A = build(s, r, l_json=l, l2_json=l2); PE.save(A, out)
    z = PC.load_traj(out); print('validate', PC.validate(z, need_envelope=True))
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest(); print('sha256', sha)
    if '--layout' in sys.argv:
        W = Path(__file__).resolve().parents[5] / 'standup/runner'; name = Path(out).name.replace('getup_', '').replace('.npz', '')
        lay = (W / 'layout_scripted_g1_back_v1.yaml').read_text()
        old = re.search(r'traj_sha256: ([0-9a-f]{64})', lay).group(1)
        lay = lay.replace(old, sha).replace('getup_back_v1.npz', Path(out).name)
        (W / ('layout_scripted_g1_' + name + '.yaml')).write_text(lay); print('layout', name)
