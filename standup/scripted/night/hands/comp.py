"""COM (pelvis frame) preserving correction for seated-phase arm edits: waist pitch (joint 14) is corrected per row (1-D Newton, every `step` rows, smoothed) so the
whole-body COM x/z in the pelvis frame equals the reference plan's. Kinematics only (flat identity pelvis)."""
import numpy as np, mujoco, planedit as PE
_S = {}
def _sim():
    if 's' not in _S:
        from gsim import Sim
        _S['s'] = Sim()
    return _S['s']
def com_pel(q29):
    sim = _sim(); m, d = sim.m, sim.d
    d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[sim.qadr] = q29
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    return d.subtree_com[1] - d.xpos[1]
def com_arm_shift(q_ref_row, q_new_row):
    return com_pel(q_new_row) - com_pel(q_ref_row)
def waist_compensate(tr_ref, tr_new, rows, step=5, smooth_rows=7, max_corr=0.35, joint=14, axis=0):
    rows = np.asarray(rows, int)
    q = np.asarray(tr_new['q_ref'], float).copy(); qr = np.asarray(tr_ref['q_ref'], float)
    corr = np.zeros(len(q)); h = 0.02
    sol = np.unique(np.r_[rows[::step], rows[-1]])
    for i in sol:
        c0 = com_pel(qr[i])[axis]; a = 0.0
        for _ in range(3):
            qq = q[i].copy(); qq[joint] += a
            e = com_pel(qq)[axis] - c0
            if abs(e) < 2e-4: break
            q2 = qq.copy(); q2[joint] += h
            g = (com_pel(q2)[axis] - com_pel(qq)[axis]) / h
            if abs(g) < 1e-3: break
            a = float(np.clip(a - e / g, -max_corr, max_corr))
        corr[i] = a
    corr[rows] = np.interp(rows, sol, corr[sol])
    k = np.ones(2 * smooth_rows + 1) / (2 * smooth_rows + 1)
    cs = np.convolve(np.pad(corr, smooth_rows, mode='edge'), k, mode='valid')
    cs[:rows.min()] = 0.0
    out = dict(tr_new); q[:, joint] += cs; out['q_ref'] = q
    return out, cs
