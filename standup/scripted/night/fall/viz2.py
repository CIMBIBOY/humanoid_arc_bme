import sys, os; os.environ.setdefault('MUJOCO_GL','egl'); sys.path.insert(0,'.')
from roll_t import *
from gsim import Camera, render_sheet
item=SETS['D0'][2]; spec={'cfg':{'passive':True,'roll_pose':roll_pose().tolist()}}
g=make_guard(spec); rig=Rig(cond_of(item)); rig.push=(item['J']/item['dur'],1.0,item['dur'],math.radians(item['ang']),0)
cam=Camera(rig.sim.m); frames=[]
times=[1.3,1.6,2.0,2.5,3.0,3.5,4.0,4.8]
tk=set(int(t/0.02) for t in times)
for i in range(int(5.0/0.02)):
    t=i*0.02; q,dq,quat,gyro=rig.measure(); cmd=g.step(t,q,dq,quat,gyro,q_cmd=rig.q_cmd)
    if cmd is not None: tgt,kp,kd=cmd['q'],cmd['kp'],cmd['kd']
    else: cc=rig.pl.step(t,q,dq,quat,gyro); tgt,kp,kd=cc['q'],cc['kp'],cc['kd']
    rig.q_cmd=tgt; rig.step(tgt,kp,kd)
    if i in tk: frames.append((cam.shot(rig.sim,az=0),'t %.1f %s'%(t,g.state)))
render_sheet(frames,sys.argv[1],cols=4)
