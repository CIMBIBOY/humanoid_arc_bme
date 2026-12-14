import sys,json,collections,numpy as np
sys.path.insert(0,'.')
import mix_h as M
n=int(sys.argv[1]) if len(sys.argv)>1 else 120
Mx=M.Mix(301,n,5)
b=Mx.base
nf=[k for k in b if not b[k]['fell']]
c=collections.Counter(); 
for k in nf:
    for p in b[k]['pairs']: c[p]+=1
print('nonfall',len(nf),'with self',sum(1 for k in nf if b[k]['hands']['t_self']>0),'min_clear med',np.median([b[k]['min_clear'] for k in nf]))
print(c.most_common(6))
bk=collections.Counter((b[k]['kind'],b[k]['hands']['t_self']>0) for k in nf); print(dict(bk))
print('t_first_hand nonfall med',np.median([b[k]['t_first_hand'] for k in nf if b[k]['t_first_hand'] is not None] or [0]))
Mx.close()
