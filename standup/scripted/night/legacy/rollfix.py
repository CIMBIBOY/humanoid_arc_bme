import sys; _ARGS2=list(sys.argv)
exec(open('/media/satiadmin/data0/claude-tmp/claude-1000/s/271752353446/scratchpad/kneelpkg/asym.py').read().rsplit("if __name__=='__main__':",1)[0])
from balance import Balancer, quat_to_rot
KI=0.0
LEG={'L':(0,3,4),'R':(6,9,10)}  # hip pitch, knee, ankle pitch
class RollBal(Balancer):
    def __init__(self, base, kr, krd, cap=0.25, kh=0.0):
        self.__dict__.update(base.__dict__); self.kr, self.krd, self.cap, self.kh = kr, krd, cap, kh; self.prev_roll=None; self.rr=0.0; self.ki=KI; self.iroll=0.0
    def __call__(self, q29, quat, com_b=None, e_ref=None):
        d, e = Balancer.__call__(self, q29, quat, com_b, e_ref)
        R=quat_to_rot(quat); roll=float(np.arctan2(R[2,1],R[2,2]))
        if self.prev_roll is not None: self.rr = 0.6*self.rr + 0.4*(roll-self.prev_roll)/self.dt
        self.prev_roll=roll
        self.iroll=float(np.clip(self.iroll+self.ki*roll*self.dt,-0.15,0.15))
        s=float(np.clip(self.kr*roll + self.krd*self.rr + self.iroll, -self.cap, self.cap))
        for side,sg in (('L',+1.0),('R',-1.0)):
            h,k,a=LEG[side]; dk=sg*s
            d[k]+=dk; d[h]-=dk/2; d[a]-=dk/2
        hr=float(np.clip(self.kh*(roll+0.15*self.rr),-0.2,0.2)); d[1]+=hr; d[7]+=hr
        return d, e
def make_player(kr,krd,kh=0.0):
    class P2(Player):
        def __init__(self, tr):
            super().__init__(tr); self.bal=RollBal(self.bal,kr,krd,kh=kh)
    return P2
def run_g(p,cond,yaw,dy,kl,kr,krd,kh=0.0,ki=0.0):
    global KI; KI=ki
    return rollout_asym(p,cond,yaw,dy,kl,150,make_player(kr,krd,kh) if (kr or krd or kh or ki) else None)
CFG=[(0.0,1.0),(0.015,0.9),(0.0,0.85)]
if __name__=='__main__':
    p=_ARGS2[1]; cs=H.conditions(7,20,cal=True)
    from multiprocessing import Pool
    gains=[tuple(float(v) for v in x.split(',')) for x in _ARGS2[2:]]
    jobs=[]
    for g in gains:
        for dy,kl in CFG:
            jobs+= [(p,*c,dy,kl,*g) for c in cs]
    with Pool(22) as pp: R=pp.starmap(run_g,jobs)
    i=0
    for g in gains:
        for dy,kl in CFG:
            summarize(f"g {g} dy {dy} kpL {kl}",R[i:i+20]); i+=20
