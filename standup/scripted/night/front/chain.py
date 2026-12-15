"""Assemble the chain of optimised stage keys (stage JSONs) into keys5 = [(t, q, gain, phase, bal)] and evaluate through the Player."""
import sys,json
HR=str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted')
sys.path.insert(0,HR); sys.path.insert(0,HR+'/night/front')
from hf_front import *
import stage2 as S
import cma_arm1 as CA

def chain_keys(stages):
    x=np.array(json.load(open(S.OUT+'arm1.json'))['x']); ks=CA.keys_from(x)
    t3=ks[2][0]
    keys5=[(ks[0][0],ks[0][1],ks[0][2],'lift',False),(ks[1][0],ks[1][1],ks[1][2],'arms',False),(ks[2][0],ks[2][1],ks[2][2],'allfours',False),(t3+1.5,ks[2][1],ks[2][2],'allfours',False)]
    t=t3+1.5; q=ks[2][1]
    for st in stages:
        xs=np.array(json.load(open(S.OUT+'stg_'+st+'.json'))['x'])
        kk,t2,q=S.stage_keys([],t,q,st,xs)
        keys5+=[(a,b,c,st,False) for (a,b,c) in kk]; t=t2
    return keys5
