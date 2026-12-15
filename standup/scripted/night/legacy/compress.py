import sys; _a=list(sys.argv)
exec(open((__import__('os').environ['ARC_SCRATCH_DIR'] + '/kneelpkg/hybrid.py')).read().split("if __name__=='__main__':")[0])
def compress(tr, a, b, f):
    n=b-a; m=int(round(n*f)); src=np.linspace(a,b-1,m)
    out={}
    for k,v in tr.items():
        v=np.asarray(v)
        if v.ndim>=1 and v.shape[0]==len(tr['q_ref']):
            if k in ('q_ref','kp','kd','com_b','e_ref'):
                lo=np.floor(src).astype(int); hi=np.minimum(lo+1,b-1); w=(src-lo)[:,None] if v.ndim==2 else (src-lo)
                mid=v[lo]*(1-w)+v[hi]*w
            else: mid=v[np.round(src).astype(int)]
            out[k]=np.concatenate([v[:a],mid,v[b:]])
        else: out[k]=v
    out['retry_row']=np.array(int(tr['retry_row'])-(n-m) if int(tr['retry_row'])>=b else int(tr['retry_row']))
    return out
V=dict(np.load(str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_v9.npz')))
plans={}
for f in (0.5,0.75):
    p=f'{K}/v9c{int(f*100)}.npz'; np.savez(p,**compress(V,350,650,f)); plans[p]=1
    hb=build(50,75); off=75+50+75-350        # v9 row r sits at r+off in hyb1
    p=f'{K}/hyb1c{int(f*100)}.npz'; np.savez(p,**compress(hb,350+off,650+off,f)); plans[p]=1
plans[str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/traj/getup_v9.npz')]=1
plans[f'{K}/hybrid_h50_b75.npz']=1
for p in plans:
    tr=load_traj(p); print(p.split('/')[-1],'rows',tr['T'],'validate',validate(tr,need_envelope=True),'peak ref rate',round(float(np.abs(np.diff(tr['q_ref'],axis=0)).max()/0.02),2))
if __name__=='__main__':
    N=int(_a[1]); cs=H.conditions(7,N,cal=True)
    from multiprocessing import Pool
    jobs=[(p,*c) for p in plans for c in cs]
    with Pool(9) as pp: R=pp.starmap(rollout,jobs)
    for i,p in enumerate(plans):
        rs=R[i*N:(i+1)*N]
        print(f"{p.split('/')[-1]:22s} stood {sum(r['stood'] for r in rs)}/{N} retries {sum(r['retries'] for r in rs)} t_floor mean {np.mean([r['t_floor'] for r in rs]):.2f} max {max(r['t_floor'] for r in rs):.2f} | t_self mean {np.mean([r['t_self'] for r in rs]):.2f} max {max(r['t_self'] for r in rs):.2f} | heatLSP max {max(r['heat_lsp'] for r in rs):.2f} mean {np.mean([r['heat_lsp'] for r in rs]):.2f}")
