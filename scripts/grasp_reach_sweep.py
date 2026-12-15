import sys, math, itertools, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))   # the repo root
from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics, _matrix_to_quat
from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
kin = G1ArmKinematics("right", use_waist=True)
q0 = np.array([0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0.0])      # waist yaw,roll,pitch + SONIC default right arm
bar = np.array([0.952, 2.389, 1.0])
def rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
rows = []
for d, lat, psi_d, alpha_d, sgn in itertools.product((0.30, 0.40, 0.50, 0.65), (-0.3, -0.15, 0.0, 0.15, 0.3), (-40, -20, 0, 20, 40), (0, 30, 60, 90, -30, -60, -90), (1, -1)):
    psi = math.pi / 2 + math.radians(psi_d)
    pel = np.array([bar[0] + lat, bar[1] - d, 0.788])
    Rp = rz(psi)
    ax = rz(math.radians(alpha_d)) @ np.array([0.0, 1.0, 0.0])            # approach direction in the world (0 = straight at the door, +-90 = along the door plane)
    bz = np.array([0.0, 0.0, 1.0]) * sgn                                  # wrist z = bar axis (vertical)
    R_w = np.stack([np.cross(ax, bz), ax, bz], 1)                         # wrist x = y x z
    tool_w = bar - ax * 0.02
    tool_p = Rp.T @ (tool_w - pel)
    R_p = Rp.T @ R_w
    r = kin.ik(Pose(tuple(tool_p), tuple(_matrix_to_quat(R_p))), q0, ori_weight=1.0, max_iters=200)
    rows.append((d, lat, psi_d, alpha_d, sgn, r.pos_err_m, r.ori_err_rad, r.q))
ok = [x for x in rows if x[5] < 0.01 and x[6] < 0.1]
print('total', len(rows), 'feasible (pos<1cm, ori<0.1rad)', len(ok))
for a in (0, 30, 60, 90, -30, -60, -90):
    for s in (1, -1):
        sub = [x for x in ok if x[3] == a and x[4] == s]
        allx = [x for x in rows if x[3] == a and x[4] == s]
        print(f'approach {a:>4} deg  wristZ {"+" if s>0 else "-"}  feasible {len(sub):>3}/{len(allx)}   best err cm {min(x[5] for x in allx)*100:5.1f} ori {min(x[6] for x in allx):.2f}')
best = sorted(ok, key=lambda x: (x[5] + x[6]))[:6]
for x in best:
    print('stance d=%.2f lat=%.2f yaw_off=%d approach=%d wristZ=%s pos %.1fmm ori %.3f waist(yaw,roll,pitch)=%s arm=%s' % (x[0], x[1], x[2], x[3], '+' if x[4] > 0 else '-', x[5]*1000, x[6], np.round(x[7][:3], 2), np.round(x[7][3:], 2)))
