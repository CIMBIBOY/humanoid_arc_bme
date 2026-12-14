import sys; _a=list(sys.argv)
exec(open('/media/satiadmin/data0/claude-tmp/claude-1000/s/271752353446/scratchpad/kneelpkg/hybrid.py').read().split("if __name__=='__main__':")[0])
def build2(hold_rows, blend_rows, roll, elb):
    out=build(hold_rows, blend_rows)
    na=75+hold_rows; n=blend_rows
    s=np.sin(np.linspace(0,np.pi,n+1)[1:])        # 0 -> 1 -> 0 bump over the blend
    q=out['q_ref']
    q[na:na+n,16]+= roll*s; q[na:na+n,23]-= roll*s   # shoulder roll out (L +, R -)
    q[na:na+n,18]+= elb*s;  q[na:na+n,25]+= elb*s    # elbows bent more
    return out
if __name__=='__main__':
    hold,blend,roll,elb=int(_a[1]),int(_a[2]),float(_a[3]),float(_a[4])
    out=build2(hold,blend,roll,elb); p=f'{K}/hybrid_h{hold}_b{blend}_r{roll}_e{elb}.npz'; np.savez(p,**out)
    print(p,'validate',validate(load_traj(p),need_envelope=True))
    cs=H.conditions(7,10,cal=True)
    from multiprocessing import Pool
    with Pool(5) as pp: R=pp.starmap(rollout,[(p,*c) for c in cs])
    print('stood',sum(r['stood'] for r in R),'/10 t_floor mean',round(np.mean([r['t_floor'] for r in R]),2),'t_self mean',round(np.mean([r['t_self'] for r in R]),2),'max',max(r['t_self'] for r in R),'heat LSP max',max(r['heat_lsp'] for r in R))
