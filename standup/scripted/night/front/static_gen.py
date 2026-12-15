"""Generic static pose search by physics settle. python static_gen.py KIND gens
KIND in allfours (forearms+knees)."""
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/front'))
from pose_lab import *
from hf_floor import gains
import cma, json, time
from multiprocessing import Pool
OUT=(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/front/')
SPEC={}
# name, lo, hi, x0
SPEC['allfours']=dict(params=[('hip_pitch',-2.2,-0.8,-1.5),('knee',0.8,2.8,1.4),('ankle_pitch',-0.4,0.5,0.3),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-2.6,0.5,-1.4),('shoulder_roll',0.0,1.5,0.2),('shoulder_yaw',-1.0,1.0,0.5),('elbow',-1.0,2.0,-0.5),('wrist_pitch',-1.5,1.5,-0.5),('wrist_roll',-1.5,1.5,-0.5)],
   pitch=75.0,z0=0.45)
SPEC['kneel']=dict(params=[('hip_pitch',-0.6,0.4,-0.1),('knee',1.0,2.8,1.8),('ankle_pitch',-0.4,0.5,0.2),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-0.8,1.0,0.0),('shoulder_roll',0.1,1.0,0.3),('elbow',0.0,1.8,0.8),('wrist_pitch',-1.0,1.0,0.0)],pitch=0.0,z0=0.62,kind='kneel')
# half-kneel: left leg forward (planted foot), right knee down. params: front hip,knee,ankle; rear hip,knee,ankle; hip roll L,R; waist; arms
SPEC['hk']=dict(params=[('left_hip_pitch',-2.0,-0.6,-1.3),('left_knee',0.8,2.4,1.6),('left_ankle_pitch',-0.6,0.3,-0.3),('right_hip_pitch',-0.5,0.5,0.0),('right_knee',1.0,2.8,1.8),
   ('right_ankle_pitch',-0.4,0.5,0.2),('left_hip_roll',-0.2,0.5,0.1),('right_hip_roll',-0.5,0.2,-0.1),('waist_pitch',-0.24,0.24,0.0),('shoulder_pitch',-0.8,1.0,0.0),
   ('shoulder_roll',0.1,1.0,0.3),('elbow',0.0,1.8,0.8)],pitch=0.0,z0=0.62,kind='hk')
# half-kneel on forearms: left foot planted, right knee down, elbows down
SPEC['hkfa']=dict(params=[('left_hip_pitch',-2.5,-1.2,-2.0),('left_hip_roll',-0.3,1.0,0.3),('left_knee',1.0,2.8,2.0),('left_ankle_pitch',-0.87,0.3,-0.5),
   ('right_hip_pitch',-2.5,-0.8,-1.6),('right_knee',0.8,2.8,1.8),('right_ankle_pitch',-0.4,0.5,0.0),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-2.6,0.5,-2.0),('shoulder_roll',0.0,1.5,0.5),('shoulder_yaw',-1.0,1.0,0.7),('elbow',-1.0,2.0,-0.5),('wrist_pitch',-1.5,1.5,-0.5),('wrist_roll',-1.5,1.5,-0.5)],
   pitch=80.0,z0=0.5,kind='hkfa')
# squat on both feet, elbows down
SPEC['sqfa']=dict(params=[('hip_pitch',-2.5,-1.2,-2.0),('hip_roll',0.0,0.8,0.2),('knee',1.5,2.88,2.5),('ankle_pitch',-0.87,0.0,-0.6),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-2.6,0.5,-2.0),('shoulder_roll',0.0,1.5,0.5),('shoulder_yaw',-1.0,1.0,0.7),('elbow',-1.0,2.0,-0.5),('wrist_pitch',-1.5,1.5,-0.5),('wrist_roll',-1.5,1.5,-0.5)],
   pitch=60.0,z0=0.5,kind='sqfa')
# bow / hip hinge on both feet, hands free
SPEC['bow']=dict(params=[('hip_pitch',-2.53,-0.6,-2.1),('hip_roll',0.0,0.5,0.2),('knee',0.2,2.88,2.4),('ankle_pitch',-0.87,0.3,-0.8),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-2.6,1.0,-1.2),('shoulder_roll',0.1,1.2,0.25),('elbow',0.0,2.0,1.0),('wrist_pitch',-1.0,1.0,0.0)],pitch=70.0,z0=0.6,kind='bow',feet=True)
# kneel shifted onto the right leg (right knee + toes support, left foot lifted forward), hands free
SPEC['kl']=dict(params=[('left_hip_pitch',-1.8,-0.3,-1.0),('left_hip_roll',-0.3,0.6,0.1),('left_knee',0.3,2.4,1.2),('left_ankle_pitch',-0.6,0.5,0.0),
   ('right_hip_pitch',-1.0,0.3,-0.3),('right_hip_roll',-0.5,0.3,-0.1),('right_knee',1.0,2.88,1.8),('right_ankle_pitch',-0.4,0.5,0.1),('waist_roll',-0.26,0.26,0.0),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-0.8,1.0,0.0),('shoulder_roll',0.1,1.0,0.4),('elbow',0.0,1.8,0.8)],pitch=0.0,z0=0.7,kind='kl')
# lunge: left foot flat in front, right foot on its toes behind (knee off the floor), hands free
SPEC['lunge']=dict(params=[('left_hip_pitch',-1.8,-0.3,-1.0),('left_hip_roll',-0.2,0.5,0.1),('left_knee',0.3,2.2,1.3),('left_ankle_pitch',-0.87,0.3,-0.3),
   ('right_hip_pitch',-0.5,0.8,0.2),('right_hip_roll',-0.5,0.2,-0.1),('right_knee',0.2,2.2,0.9),('right_ankle_pitch',-0.4,0.52,0.4),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-0.8,1.0,0.0),('shoulder_roll',0.1,1.0,0.4),('elbow',0.0,1.8,0.8)],pitch=0.0,z0=0.8,kind='lunge')
# staggered stand: both feet flat on the floor, left foot ahead, legs nearly straight (end pose of the kneeling route)
SPEC['stag']=dict(params=[('left_hip_pitch',-1.2,0.2,-0.5),('left_hip_roll',-0.2,0.4,0.05),('left_knee',0.0,1.8,0.5),('left_ankle_pitch',-0.6,0.4,0.0),
   ('right_hip_pitch',-0.6,0.6,0.1),('right_hip_roll',-0.4,0.2,-0.05),('right_knee',0.0,1.8,0.3),('right_ankle_pitch',-0.6,0.5,0.0),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-0.8,1.0,0.0),('shoulder_roll',0.1,1.0,0.4),('elbow',0.0,1.8,0.8)],pitch=0.0,z0=0.8,kind='lunge',feet=True)
SPEC['kt']=dict(params=SPEC['kl']['params'],pitch=0.0,z0=0.7,kind='kl',kt=True)   # kneel shifted onto the right shin, left knee up, left TOE still on the floor
SPEC['hkf']=dict(params=SPEC['hkfa']['params'],pitch=80.0,z0=0.5,kind='hkf')
# sitting on the heels: child's pose on the elbows / seiza upright, hands free. contacts allowed: knee, ankle (foot), hip links (pelvis on the heels), elbows (child)
SPEC['child']=dict(params=[('hip_pitch',-2.53,-1.4,-2.3),('knee',2.0,2.88,2.7),('ankle_pitch',-0.4,0.52,0.2),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-2.6,0.5,-2.0),('shoulder_roll',0.0,1.5,0.5),('shoulder_yaw',-1.0,1.5,0.7),('elbow',-1.0,2.0,-0.5),('wrist_pitch',-1.5,1.5,-0.5),('wrist_roll',-1.5,1.5,-0.5)],pitch=80.0,z0=0.4,kind='child')
SPEC['seiza']=dict(params=[('hip_pitch',-2.53,-1.2,-2.2),('knee',1.8,2.88,2.7),('ankle_pitch',-0.4,0.52,0.2),('waist_pitch',-0.24,0.24,0.0),
   ('shoulder_pitch',-0.8,1.0,0.0),('shoulder_roll',0.1,1.0,0.4),('elbow',0.0,1.8,0.8),('wrist_pitch',-1.0,1.0,0.0)],pitch=0.0,z0=0.5,kind='seiza')
def build(kind,x):
    return mkpose(**{n:float(v) for (n,lo,hi,x0),v in zip(SPEC[kind]['params'],x)})
def cost(args):
    kind,x=args; x=np.asarray(x); q=build(kind,x); sp=SPEC[kind]
    if sp.get('feet'): sim,mon,L=settle_feet(q,T=1.5,gain=gains(arm=3.0,leg=2.0,waist=4.0))
    else: sim,mon,L=settle(q,sp['pitch'],sp['z0'],T=1.5,gain=gains(arm=3.0,leg=2.0,waist=4.0))
    s=mon.summary(); z=sim.pelvis_z(); dz=abs(L['z'][-1]-L['z'][-25])
    if sp.get('kind') in ('kl','lunge'):
        tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF; fc=contacts(sim); tl=sim.tilt_deg()
        if sp['kind']=='kl':
            want={'floor:right_knee_link','floor:right_ankle_roll_link'}
            if sp.get('kt'): want=want|{'floor:left_ankle_roll_link'}
        else:
            want={'floor:left_ankle_roll_link','floor:right_ankle_roll_link'}
        pen=3*len(set(fc)^want)
        c=pen-5*min(z,0.7)+0.05*max(0,tl-5)+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+30*dz+2*max(0,tau.max()-0.7)
        return c, dict(z=round(z,3),tilt=round(tl,1),clear=s['min_clear'],ts=s['t_self'],tau=round(float(tau.max()),2),dz=round(dz,4),floor=sorted(fc))
    if sp.get('kind')=='bow':
        tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF; fc=contacts(sim); tl=sim.tilt_deg()
        bad=[k for k in fc if 'ankle_roll' not in k]
        pen=3*(1-('floor:left_ankle_roll_link' in fc))+3*(1-('floor:right_ankle_roll_link' in fc))+3*len(bad)
        c=pen-6*min(z,0.55)+0.04*abs(tl-80)+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+30*dz+2*max(0,tau.max()-0.7)
        return c, dict(z=round(z,3),tilt=round(tl,1),clear=s['min_clear'],ts=s['t_self'],tau=round(float(tau.max()),2),dz=round(dz,4),floor=sorted(fc))
    if sp.get('kind') in ('child','seiza'):
        tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF; fc=contacts(sim); tl=sim.tilt_deg()
        okc=('knee','ankle_roll','hip_') + (('shoulder_yaw','elbow') if sp['kind']=='child' else ())
        bad=[k for k in fc if not any(h in k for h in okc)]
        pen=3*(2-sum(1 for k in fc if 'knee' in k))+3*len(bad)
        if sp['kind']=='child': pen+=2*(1-min(1,sum(1 for k in fc if 'shoulder_yaw' in k or 'elbow' in k)))+0.03*abs(tl-100)
        else: pen+=0.1*max(0,tl-8)-3*min(z,0.45)
        c=pen+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+30*dz+2*max(0,tau.max()-0.7)
        return c, dict(z=round(z,3),tilt=round(tl,1),clear=s['min_clear'],ts=s['t_self'],tau=round(float(tau.max()),2),dz=round(dz,4),floor=sorted(fc))
    if sp.get('kind')=='hkf':
        tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF; fc=contacts(sim)
        bad=[k for k in fc if any(h in k for h in ('hand','wrist_pitch','wrist_yaw','torso','pelvis','hip'))]
        d=sim.d; m=sim.m; hh=d.xpos[m.body('torso_link').id]-d.xpos[sim.pelvis]; hh[2]=0; hh/=np.linalg.norm(hh)
        xf=(d.xpos[m.body('left_ankle_roll_link').id]-d.xpos[sim.pelvis])@hh; xk=(d.xpos[m.body('right_knee_link').id]-d.xpos[sim.pelvis])@hh
        pen=3*(1-('floor:left_ankle_roll_link' in fc))+3*('floor:left_knee_link' in fc)+3*(1-('floor:right_knee_link' in fc))
        arm=sum(1 for k in fc if 'shoulder_yaw' in k or 'elbow' in k); pen+=2*(2-min(arm,2))+12*max(0,0.18-xf)+12*max(0,xk+0.0)
        c=pen-5*min(z,0.4)+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+15*dz+2*max(0,tau[15:29].max()-0.5)+2*max(0,tau[:15].max()-0.8)+2*len(bad)
        return c, dict(z=round(z,3),tilt=round(sim.tilt_deg(),1),xfoot=round(float(xf),3),xknee_r=round(float(xk),3),clear=s['min_clear'],tf=s['t_floor'],ts=s['t_self'],tau_a=round(float(tau[15:29].max()),2),tau_l=round(float(tau[:15].max()),2),dz=round(dz,4),floor=sorted(fc))
    if sp.get('kind') in ('hkfa','sqfa'):
        tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF; fc=contacts(sim)
        bad=[k for k in fc if any(h in k for h in ('hand','wrist_pitch','wrist_yaw','torso','pelvis','hip'))]
        pen=3*(1-('floor:left_ankle_roll_link' in fc))+3*('floor:left_knee_link' in fc)
        if sp['kind']=='hkfa': pen+=3*(1-('floor:right_knee_link' in fc))
        else: pen+=3*(1-('floor:right_ankle_roll_link' in fc))+3*sum(1 for k in fc if 'knee' in k)
        arm=sum(1 for k in fc if 'shoulder_yaw' in k or 'elbow' in k)
        pen+=2*(2-min(arm,2))
        c=pen-5*min(z,0.4)+20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+15*dz+2*max(0,tau[15:29].max()-0.5)+2*max(0,tau[:15].max()-0.8)+2*len(bad)
        return c, dict(z=round(z,3),tilt=round(sim.tilt_deg(),1),clear=s['min_clear'],tf=s['t_floor'],ts=s['t_self'],tau_a=round(float(tau[15:29].max()),2),tau_l=round(float(tau[:15].max()),2),dz=round(dz,4),floor=sorted(fc))
    if sp.get('kind') in ('kneel','hk'):
        tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF; fc=contacts(sim)
        bad=[k for k in fc if any(h in k for h in ('hand','wrist','torso','pelvis','elbow','shoulder','hip'))]
        tl=sim.tilt_deg()
        if sp['kind']=='kneel': pen=3*(2-sum(1 for k in fc if 'knee' in k))
        else: pen=3*(1-('floor:right_knee_link' in fc))+3*('floor:left_knee_link' in fc)+3*(1-('floor:left_ankle_roll_link' in fc))
        c0=pen
        c=c0-4*min(z,0.7)+ 0.05*max(0,tl-5)+ 20*max(0,0.04-s['min_clear'])+5*s['t_floor']+8*s['t_self']+15*dz+2*max(0,tau.max()-0.7)+3*len(bad)
        return c, dict(z=round(z,3),tilt=round(tl,1),clear=s['min_clear'],tf=s['t_floor'],ts=s['t_self'],tau=round(float(tau.max()),2),dz=round(dz,4),floor=sorted(fc))
    tau=np.abs(np.array(L['tau'][-10:])).mean(0)/EFF
    fc=contacts(sim)
    knees=sum(1 for k in fc if 'knee' in k)
    # only chain links on the floor allowed: knee, shin?(knee_link), ankle roll (toes), elbow / shoulder_yaw (upper arm), wrist_roll(forearm)?
    bad=[k for k in fc if any(h in k for h in ('hand','wrist_pitch','wrist_yaw','torso','pelvis','hip'))]
    com=sim.com(); 
    c=-6*min(z,0.34) + 20*max(0,0.04-s['min_clear']) + 5*s['t_floor'] + 8*s['t_self'] + 15*dz + 2*max(0,tau[15:29].max()-0.5)+2*max(0,tau[0:15].max()-0.7)+ 1.5*len(bad)+ 1.0*(2-min(knees,2))
    return c, dict(z=round(z,3),tilt=round(sim.tilt_deg(),1),clear=s['min_clear'],tf=s['t_floor'],ts=s['t_self'],tau_a=round(float(tau[15:29].max()),2),tau_l=round(float(tau[:15].max()),2),floor=sorted(fc))
if __name__=='__main__':
    kind=sys.argv[1]; gens=int(sys.argv[2]); sp=SPEC[kind]; P=sp['params']
    LO=np.array([p[1] for p in P]); HI=np.array([p[2] for p in P]); x0=np.array([p[3] for p in P])
    es=cma.CMAEvolutionStrategy((x0-LO)/(HI-LO),0.25,{'bounds':[0,1],'popsize':18,'seed':2,'verbose':-9}); pool=Pool(6); best=(1e9,None,None)
    for g in range(gens):
        us=es.ask(); xs=[LO+np.asarray(u)*(HI-LO) for u in us]; res=pool.map(cost,[(kind,x) for x in xs]); fs=[r[0] for r in res]; es.tell(us,fs)
        k=int(np.argmin(fs))
        if fs[k]<best[0]: best=(fs[k],xs[k],res[k][1]); json.dump({'x':xs[k].tolist(),'names':[p[0] for p in P],'cost':fs[k],'info':res[k][1]},open(OUT+kind+'.json','w'))
        print(g,round(min(fs),2),res[k][1],flush=True)
