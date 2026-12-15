import sys; sys.path.insert(0,'.')
from fg_opt import *
spec0=json.load(open('g1.json'))
items=sector_items('f',12)
for arf,wait,rate in ((0.6,0.2,0.2),(1.0,0.3,0.2),(1.4,0.35,0.2),(0.0,0.2,0.2),(1.0,0.3,0.1)):
    spec=json.loads(json.dumps(spec0)); spec['cfg'].update(arm_roll_first=arf,arm_wait_max=wait,rate=rate)
    S=[];F=[]
    for it in items:
        r=run_episode(cond_of(it),push=(it['J']/it['dur'],it['dur'],math.radians(it['ang'])),body=1,guard=make_guard(spec),T_after=2.0)
        S.append(r['t_self']);F.append(r['t_floor'])
    print(arf,wait,rate,'self mean',round(np.mean(S),3),'self==0',sum(x==0 for x in S),'floor mean',round(np.mean(F),2),'floor==0',sum(x==0 for x in F),flush=True)
