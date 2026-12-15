import sys,itertools,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands')); 
import numpy as np, bk, planedit as PE, hf_lib as H, export
from multiprocessing import Pool
D=(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/back')
BASE=export.build(D+'/sit_final.json',None,ankle=0.2,tau=75.0)
cs=H.conditions(31,12,cal=True)
_rr=np.random.default_rng(9)
for k in (3,6,9): cs[k][0]['rand']['dmass']=float(_rr.uniform(4.0,4.6))
AS=[None,bk.SETS['E1']['asym'],bk.SETS['E2']['asym'],bk.SETS['E3']['asym']]
jobs=[(c,y,AS[k%4]) for k,(c,y) in enumerate(cs)]
ANCH=(2.8,5.8,8.0)
def one(a):
    p,(c,y,asy)=a
    tr=PE.arm_edit2(BASE,np.array([p,p]),anchors=ANCH,ramp0=2.0)
    r=bk.rollout(tr,c,y,asy,keep=False,hold=1.0); return r['stood'],r['t_floor'],r['t_self']
if __name__=='__main__':
    pool=Pool(7); out=[]
    for p in itertools.product((-0.6,-0.3,0.0),(0.0,0.3,0.6,0.9),(-0.6,-0.3,0.0,0.3)):
        R=pool.map(one,[(p,j) for j in jobs]); st=sum(r[0] for r in R); tf=np.mean([r[1] for r in R]); ts=np.mean([r[2] for r in R])
        out.append((st,tf+ts,p,tf,ts)); print(p,'stood',st,'floor %.2f self %.2f'%(tf,ts),flush=True)
    out.sort(key=lambda o:(-o[0],o[1])); print('BEST',out[:6])
