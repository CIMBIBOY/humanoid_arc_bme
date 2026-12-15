import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import bk, numpy as np, player_core as PC
from player_core import load_traj
class PL(PC.Player):
    log=[]
    def step(self,t,q,dq,quat,gyro):
        r=super().step(t,q,dq,quat,gyro); PL.log.append((r['row'],r['rho'],self.bal.error(q,quat)[0]-self.tr['e_ref'][r['row']][0])); return r
cs,asym=bk.set_conditions(sys.argv[2]); ci=int(sys.argv[3]); t0,t1,dt=float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6])
for f in sys.argv[1].split(','):
    PL.log=[]; tr=load_traj(f); r=bk.rollout(tr,*cs[ci],asym,player_cls=PL,hold=0.0); L=r['L']; print(f.split('/')[-1],'stood',r['stood'])
    for t in np.arange(t0,t1,dt):
        i=min(int(t/.02),len(L['t'])-1); lg=PL.log[i]; q=L['q'][i]
        print('  %.1f z %.2f pitch %4.0f row %d rho %.2f ex %.3f tauhip %5.1f %5.1f waist %.2f sh %.2f %.2f roll %.2f %.2f'%(t,L['z'][i],L['pitch'][i],lg[0],lg[1],lg[2],*L['tauhip'][i],q[14],q[15],q[22],q[16],q[23]))
