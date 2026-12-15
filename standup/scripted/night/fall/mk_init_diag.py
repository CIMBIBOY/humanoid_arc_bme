import sys,json; sys.path.insert(0,'.')
from fg_opt import *
def f_to_s(cls,v):
    d=dict(zip([n for n,*_ in SPEC[cls]],v))
    s={n:x for n,_,_,x in SPEC['s']}
    s.update(hip_p=d['hip_p'],knee=d['knee'],ank_p=d['ank_p'],waist_p=d['waist_p'],Lsp=d['sh_p'],Lsr=d['sh_r'],Lsy=d['sh_y'],Lel=d['el'],Lwr=d['wr'],Lwp=d['wp'],
             Rsp=d['sh_p'],Rsr=d['sh_r'],Rsy=d['sh_y'],Rel=d['el'],Rwr=d['wr'],Rwp=d['wp'],kp_leg=d['kp_leg'],kp_leg_land=d['kp_leg_land'],kp_arm=d['kp_arm'],land_tilt=d['land_tilt'])
    return [s[n] for n,*_ in SPEC['s']]
xs=json.load(open('opt_s5.json'))['x']; xf=f_to_s('f',json.load(open('opt_f_v3.json'))['x']); xb=f_to_s('b',json.load(open('opt_b_v3.json'))['x'])
json.dump({'x':[(a+b)/2 for a,b in zip(xf,xs)]},open('init_fl.json','w'))
json.dump({'x':[(a+b)/2 for a,b in zip(xb,xs)]},open('init_bl.json','w'))
print('ok')
