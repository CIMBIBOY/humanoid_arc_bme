import sys, os; os.environ.setdefault('MUJOCO_GL','egl'); sys.path.insert(0,'.'); sys.path.insert(0,'../..')
from fg_eval import *
from gsim import Camera, render_sheet
def sheet(item, spec, path, times, T_after=3.0, az=None):
    g=make_guard(spec); c=cond_of(item)
    rig=Rig(c); 
    rig.push=(item['J']/item['dur'],1.0,item['dur'],math.radians(item['ang']),0)
    cam=Camera(rig.sim.m); frames=[]
    n=int((1.0+T_after)/0.02); tk=set(int(round((1.0+t)/0.02)) for t in times)
    for i in range(n):
        t=i*0.02; q,dq,quat,gyro=rig.measure()
        cmd=g.step(t,q,dq,quat,gyro,q_cmd=rig.q_cmd) if g else None
        if cmd is not None: tgt,kp,kd=cmd['q'],cmd['kp'],cmd['kd']
        else:
            cc=rig.pl.step(t,q,dq,quat,gyro); tgt,kp,kd=cc['q'],cc['kp'],cc['kd']
        rig.q_cmd=tgt; rig.step(tgt,kp,kd)
        if i in tk:
            frames.append((cam.shot(rig.sim,az=az),'t+%.2f %s tilt %.0f'%(t-1.0,g.state if g else '',rig.sim.tilt_deg())))
    render_sheet(frames,path,cols=4)
if __name__=='__main__':
    kind,idx,gpath,out=sys.argv[1:5]
    if kind=='T': SETS['T']=json.load(open('train.json'))
    spec=None if gpath=='none' else json.load(open(gpath))
    times=[float(x) for x in (sys.argv[5] if len(sys.argv)>5 else '0.2,0.4,0.6,0.8,1.0,1.2,1.5,2.0').split(',')]
    az=float(sys.argv[6]) if len(sys.argv)>6 else None
    sheet(SETS[kind][int(idx)],spec,out,times,az=az)
