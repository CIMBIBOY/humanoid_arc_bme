"""CMA: arm choreography prone -> (arms) -> all-fours. params: A1(6), A2(6), t1,t2 ; final arms+legs from allfours.json"""
import sys,json,time; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from hf_front import *
import static_gen as SG
import cma
from multiprocessing import Pool
G=gains(arm=3.0,leg=2.0,waist=4.0)
d=json.load(open(SG.OUT+'allfours.json')); qA=SG.build('allfours',np.array(d['x']))
AN=['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_pitch','wrist_roll']
ALO=np.array([-2.6,0.0,-1.5,-1.0,-1.5,-1.5]); AHI=np.array([2.6,1.8,1.5,2.0,1.5,1.5])
LO=np.r_[ALO,ALO,0.5,1.0,1.0]; HI=np.r_[AHI,AHI,2.0,3.0,3.0]
Q_STRAIGHT=lambda **kw: mkpose(ankle_pitch=0.0,**kw)
def keys_from(x):
    A1=dict(zip(AN,x[0:6])); A2=dict(zip(AN,x[6:12])); t1,dt2,dt3=x[12:15]
    t2=t1+dt2; t3=t2+dt3
    q1=Q_STRAIGHT(**A1); q2=Q_STRAIGHT(**A2)
    return [(t1,q1,G),(t2,q2,G),(t3,qA*0+qA,G),(t3+1.5,qA,G)]
CS=SG_CS=None
def evaluate(x,cs,tl=False):
    keys=keys_from(x); out=[]
    for (c,yaw) in cs:
        sim,mon,L=rollout_keys(keys,c,yaw,log=True)
        z=np.array(L['z']); tf=np.array(L['tf']); ts=np.array(L['ts'])
        # lift-off allowance: contacts before the first clean tick of a 0.3s window are the start contact
        out.append(dict(zend=float(z[-1]),tilt=float(L['tilt'][-1]),tf=float(tf[-1]-tf[min(len(tf)-1,15)]),ts=float(ts[-1]-ts[min(len(ts)-1,15)]),clear=float(mon.min_clear),
                        tf_all=float(tf[-1]),ts_all=float(ts[-1]),taumax=float(np.abs(np.array(L['tau'])/EFF).max())))
    return out
def cost(x,cs=None):
    cs=cs or CS
    r=evaluate(x,cs)
    c=np.mean([ 6*max(0,0.33-o['zend'])+ 3*o['tf']+3*o['ts']+0.3*o['tf_all']+0.3*o['ts_all'] for o in r])+ 2*max(o['tf']+o['ts'] for o in r)
    return float(c), r
def ev(x): return cost(np.asarray(x))
if __name__=='__main__':
    CS=conds(101,4)
    # init: arms up, then sphinx-ish, then allfours arms
    A1=[1.3,0.5,0.0,0.3,0.0,0.0]; A2=[-1.3,0.3,0.7,-0.9,-0.9,-1.5]
    x0=np.r_[A1,A2,1.0,1.5,2.0]
    es=cma.CMAEvolutionStrategy((x0-LO)/(HI-LO),0.2,{'bounds':[0,1],'popsize':24,'seed':5,'verbose':-9})
    pool=Pool(6); best=(1e9,None)
    for g in range(int(sys.argv[1])):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]
        res=pool.map(ev,xs); fs=[r[0] for r in res]; es.tell(us,fs); k=int(np.argmin(fs))
        if fs[k]<best[0]:
            best=(fs[k],xs[k]); json.dump({'x':xs[k].tolist(),'cost':fs[k]},open(SG.OUT+'arm1.json','w'))
        r=res[k][1]
        print(g,round(fs[k],2),[ (round(o['zend'],2),round(o['tf'],2),round(o['ts'],2)) for o in r],flush=True)
