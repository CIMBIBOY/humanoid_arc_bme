"""Build the fixed eval sets D0 (40 unrecoverable pushes), D1 (same + asymmetries), D2 (40 small recoverable pushes). -> sets.json"""
import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_sim import *
from multiprocessing import Pool
import os
BODY=int(os.environ.get('FG_BODY','0'))
cs=H.conditions(101,40,cal=True)
DUR=0.15
def falls(args):
    ci,ang,J,dur,asym=args
    c=make_cond(cs[ci][0],friction=asym.get('friction'),dy=asym.get('dy',0.0),kpL=asym.get('kpL',1.0))
    if asym.get('kpR'): c=add_kpR(c,asym['kpR'])
    r=run_episode(c,push=(J/dur,dur,math.radians(ang)),body=BODY,T_after=3.5)
    return r['fell'],r['end_pose'],r['tilt_end']
def add_kpR(c,s):
    c=dict(c); r=dict(c['rand']); ks=np.asarray(r.get('kp_scale',np.ones(29)),float).copy(); ks[6:12]*=s; r['kp_scale']=ks.tolist(); c['rand']=r; return c
def jcrit(p):
    ang=p
    lo,hi=(5.0,80.0) if BODY==0 else (8.0,160.0)
    for _ in range(9):
        mid=0.5*(lo+hi)
        f=falls((0,ang,mid,DUR,{}))[0]
        if f: hi=mid
        else: lo=mid
    return hi
if __name__=='__main__':
    angs=list(range(0,360,30))
    with Pool(5) as p: J=p.map(jcrit,angs)
    print(dict(zip(angs,[round(j,1) for j in J])))
    json.dump(dict(zip(map(str,angs),J)),open('jcrit.json' if BODY==0 else 'jcrit_pelvis.json','w'))
