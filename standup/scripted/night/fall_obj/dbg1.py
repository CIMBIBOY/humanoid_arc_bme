import sys; sys.path.insert(0,'.')
import objlib as O, numpy as np, json
import mix_h as M, mix_h3 as M3
idx=int(sys.argv[1])
spec=json.load(open('../fall/final_spec_v3.json'))
out={}
for obj in (0,1):
    O.OBJ[0]=obj
    it=O.build_item_obj(501,idx,250)
    ep=it[0]; log=[]
    ow=ep.world.tick
    def tick(*a,**k):
        r=ow(*a,**k); s=ep.sim
        log.append((round(float(s.d.time),2), s.q()[22:29].round(2).tolist(), float(s.d.xpos[s.m.body('right_wrist_yaw_link').id][2]), float(s.tilt_deg())))
        return r
    ep.world.tick=tick
    ev=M3.run_event3(it,spec)
    print('obj',obj,ev['hands'],ev['t_fire_rel'],ev['pairs'],ev['pose'])
    out[obj]=log
t0=out[0][0][0]
for i in range(0,min(len(out[0]),len(out[1])),6):
    a,b=out[0][i],out[1][i]
    print(a[0],b[0],'q0',a[1],'q1',b[1],'z',round(a[2],2),round(b[2],2),'tilt',round(a[3]),round(b[3]))
    if i>400: break
