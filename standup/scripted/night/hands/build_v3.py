"""Builds a hands-clearance back plan from getup_back_v2: stage L (cma_h4 knots 1.9-6.2 s: arms + waist), stage E (cma_e knots, start / swing), stage Z (cma_z knots, squat / rise, COM compensated),
optional finger posture (hand_q). getup_back_v2 / v2w / v1 are not touched.
python night/hands/build_v3.py OUT.npz --L night/hands/data/h4_final.json [--E e.json] [--Z z.json] [--L5 h5.json] [--hand pose_name,t0,t1,t2,t3] [--layout]"""
import sys, json, hashlib, re
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, planedit as PE, player_core as PC
from pathlib import Path
V2 = str(Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_back_v2.npz')
def arg(k, d=None):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
def build(L=None, E=None, Z=None, hand=None, base=V2, L5=None):
    A = PC.load_traj(base)
    if L:
        import cma_h4 as CL
        A = CL.tr_of(A, np.array(json.load(open(L))['x']), use_comp=False)
    if E:
        import cma_e as CE
        A = CE.tr_of(A, np.array(json.load(open(E))['x']), use_comp=False)
    if Z:
        import cma_z as CZ
        A = CZ.tr_of(A, np.array(json.load(open(Z))['x']))
    if L5:
        import cma_h5 as C5
        A = C5.tr_of(A, np.array(json.load(open(L5))['x']), use_comp=False)
    q = np.asarray(A['q_ref'], float)
    A['q_ref'] = np.clip(q, PC.JOINT_RANGE[:, 0] + 1e-4, PC.JOINT_RANGE[:, 1] - 1e-4)
    if hand:
        import handq
        nm, t0, t1, t2, t3 = hand.split(',')
        A = handq.with_hand(A, handq.curl(*{'fist': (1.5, 1.5, 1.8), 'half': (0.8, 0.8, 1.0)}[nm]), float(t0), float(t1), float(t2), float(t3))
    return A
if __name__ == '__main__':
    out = sys.argv[1]
    A = build(arg('--L'), arg('--E'), arg('--Z'), arg('--hand'), L5=arg('--L5'))
    PE.save(A, out); z = PC.load_traj(out); print('validate', PC.validate(z, need_envelope=True))
    sha = hashlib.sha256(open(out, 'rb').read()).hexdigest(); print('sha256', sha)
    if '--layout' in sys.argv:
        W = Path(__file__).resolve().parents[4] / 'standup/runner'; name = Path(out).name.replace('getup_', '').replace('.npz', '')
        lay = (W / 'layout_scripted_g1_back_v2.yaml').read_text()
        old = re.search(r'traj_sha256: ([0-9a-f]{64})', lay).group(1)
        lay = lay.replace(old, sha).replace('getup_back_v2.npz', Path(out).name)
        (W / ('layout_scripted_g1_' + name + '.yaml')).write_text(lay); print('layout', name)
