import sys,os; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
os.environ.setdefault('MUJOCO_GL','egl')
import bk, numpy as np, mujoco
from player_core import load_traj
from PIL import Image
def render(trpath, times, out, name='E0', idx=0, cam=None):
    tr=load_traj(trpath) if isinstance(trpath,str) else trpath
    cs,asym=bk.set_conditions(name); c,y=cs[idx]
    frames=[]; st={}
    rdr=None
    def probe(sim,t,cmd):
        nonlocal rdr
        for tt in times:
            if abs(t-tt)<0.01:
                if rdr is None: rdr=mujoco.Renderer(sim.m,480,640)
                cam_=mujoco.MjvCamera(); cam_.type=mujoco.mjtCamera.mjCAMERA_FREE
                cam_.lookat=sim.d.xpos[sim.pelvis]+np.array([0,0,0.15]); cam_.distance=1.8; cam_.azimuth=cam[0] if cam else 90; cam_.elevation=cam[1] if cam else -10
                rdr.update_scene(sim.d,cam_); frames.append(rdr.render().copy())
    bk.rollout(tr,c,y,asym,keep=False,hold=0.2,probe=probe,t_max=max(times)+0.1)
    img=np.concatenate(frames,axis=1) if len(frames)<=4 else np.concatenate([np.concatenate(frames[i:i+4],axis=1) for i in range(0,len(frames),4)],axis=0)
    Image.fromarray(img).save(out)
if __name__=='__main__':
    ts=[float(x) for x in sys.argv[3].split(',')]
    cam=(float(sys.argv[4]),float(sys.argv[5])) if len(sys.argv)>5 else None
    render(sys.argv[1],ts,sys.argv[2],cam=cam)
