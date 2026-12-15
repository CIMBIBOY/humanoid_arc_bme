"""Round 2 key builders: prone -> all-fours (arm1) -> forearm tripod (foot planted ahead) -> quasi-static kinematic path -> hands-free half-kneel."""
import sys,json
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
import numpy as np
import stage2 as S, tripod as TR
from hf_front import mkpose
def keys_tri(name='tripod2',mv=2.5,dwell=2.0):
    keys0,t0,q0=S.make_prefix(); d=json.load(open(S.OUT+name+'.json'))
    qt=mkpose(base=q0,**{n:float(v) for (n,_,_,_),v in zip(TR.P,d['x'])})
    k=[(a,b,c,'f2') for (a,b,c) in keys0]
    return [(a,b,c,'prone2tripod',False) for (a,b,c) in keys0]+[(t0+mv,qt,S.G,'tripod',False),(t0+mv+dwell,qt,S.G,'tripod',False)], t0+mv+dwell, qt
def keys_path(name='kinpath',mv=2.5,dwell=2.0,dt=1.2,final_dwell=2.0):
    k,t,qt=keys_tri(mv=mv,dwell=dwell); d=json.load(open(S.OUT+name+'.json')); path=[np.array(p) for p in d['path']]
    k=list(k); t=t
    # first path pose = tripod pose in the kinematic parametrisation; move there then follow
    for p in path[1:]:
        t+=dt; k.append((t,p,S.G,'rock',False))
    k.append((t+final_dwell,path[-1],S.G,'rock',False))
    return k,t+final_dwell,path[-1]
