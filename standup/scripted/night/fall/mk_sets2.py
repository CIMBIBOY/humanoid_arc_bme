import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from mk_sets import *
J0=json.load(open('jcrit.json' if BODY==0 else 'jcrit_pelvis.json')); angs=np.array(sorted(map(int,J0))); Jv=np.array([J0[str(a)] for a in angs])
def jc(a):
    a=a%360; return float(np.interp(a,np.r_[angs,360],np.r_[Jv,Jv[0]]))
rng=np.random.default_rng(2026)
n=40
base=(np.arange(n)+rng.uniform(0,1,n))*360.0/n; rng.shuffle(base)
dur=rng.uniform(0.08,0.2,n)
m0=rng.uniform(1.3,2.2,n); m2=rng.uniform(0.3,0.7,n)
dy=rng.choice([-0.015,0.015],n); side=rng.choice([0,1],n)
def asym(i):
    a={'dy':float(dy[i]),'friction':0.6}
    if side[i]==0: a['kpL']=0.9
    else: a['kpR']=0.9
    return a
def fix(args):
    i,kind=args
    ang=float(base[i]); d=float(dur[i])
    if kind=='D0': J=jc(ang)*m0[i]; asy={}
    elif kind=='D1': J=jc(ang)*m0[i]; asy=asym(i)
    else: J=jc(ang)*m2[i]; asy={}
    for _ in range(8):
        f,ep,te=falls((i,ang,J,d,asy))
        if kind=='D2':
            if not f and te<10: break
            J*=0.85
        else:
            if f: break
            J*=1.15
    return dict(i=i,ang=ang,J=J,dur=d,asym=asy,base_fell=bool(f),base_end=ep,body=BODY)
if __name__=='__main__':
    out={}
    with Pool(5) as p:
        for kind in ('D0','D1','D2'):
            out[kind]=p.map(fix,[(i,kind) for i in range(n)])
            print(kind,'fell',sum(r['base_fell'] for r in out[kind]),'J range',min(r['J'] for r in out[kind]),max(r['J'] for r in out[kind]), {k:sum(1 for r in out[kind] if r['base_end']==k) for k in set(r['base_end'] for r in out[kind])})
    json.dump(out,open('sets.json' if BODY==0 else 'sets_pelvis.json','w'),indent=1)
