import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands'))
import numpy as np, planedit as PE, time
from player_core import load_traj
B=load_traj('traj/getup_back_v1.npz')
rows=np.arange(462,880,20)
for name,offs in (('arms fwd -0.4',(-0.4,0,0)),('abd +0.6',(0,0.6,0)),('elbow +0.5',(0,0,0.5)),('arms fwd -0.4 abd 0.5',(-0.4,0.5,0))):
    A=PE.arm_edit2(B,np.array([offs]*7),anchors=(10.4,11.4,12.4,13.4,14.4,15.4,16.6,17.8),ramp0=9.5)
    t=time.time(); d=PE.com_shift(B,A,rows)
    print(name,'max |dex| %.3f dey %.3f'%(np.abs(d[:,0]).max(),np.abs(d[:,1]).max()),'(%.1fs)'%(time.time()-t))
