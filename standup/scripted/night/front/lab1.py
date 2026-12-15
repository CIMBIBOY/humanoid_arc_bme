import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
# all-fours on forearms + knees
def pose(hip,knee,ank,waist,shp,shr,elb,wr,hroll=0.0,shy=0.0):
    q=sym_pose([hip,hroll,knee,ank,waist,shp,shr,elb,wr])
    return q
for shp in (-1.2,-1.5):
  for elb in (-0.5,0.3,1.0,1.5):
    for hip,knee in ((-1.5,1.9),(-1.2,1.6)):
        q=pose(hip,knee,0.3,0.0,shp,0.1,elb,0.0)
        sim,mon,L=settle(q,pitch_deg=75,z0=0.45)
        report(sim,mon,L,f"shp{shp} elb{elb} hip{hip} knee{knee}")
