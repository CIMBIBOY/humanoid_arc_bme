import numpy as np, sys
sys.path.insert(0,'pydeps')
from opt_stage import sample_cond, make_start
import stages
rng=np.random.default_rng(5)
st=stages.STAGES['squat']
for i in range(16):
    c=sample_cond(rng, nominal=(i==0))
    sim,_=make_start(c, st)
    print(i, round(c['rand'].get('friction',1),2), round(c['rand'].get('dmass',0),2), 'z',round(sim.pelvis_z(),3),'tilt',round(sim.tilt_deg(),1))
