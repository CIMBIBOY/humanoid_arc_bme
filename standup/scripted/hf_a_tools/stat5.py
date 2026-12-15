import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3] / 'standup/scripted'))
import numpy as np, cma, mujoco, json
exec(open('stat3.py').read().split("D=float")[0])
path=[]; xprev=None
for D in (-0.80,-0.65,-0.5,-0.4,-0.32,-0.25,-0.2,-0.16,-0.12,-0.09):
    def cost(u):
        x=lo+np.clip(u,0,1)*(hi-lo); I=info(mk(x))
        marg=min(I['comx']-I['x0'], I['x1']-I['comx'])
        c=-8*marg+60*max(0,-0.005-I['zmin'])+40*max(0,I['zS']-0.02)+30*abs(I['xS']-D)
        if xprev is not None: c+=0.3*np.sum((x-xprev)**2)
        return c
    x00=0.5*np.ones(7) if xprev is None else (xprev-lo)/(hi-lo)
    es=cma.CMAEvolutionStrategy(np.clip(x00,0.01,.99),0.25,{'bounds':[0,1],'popsize':30,'seed':5,'verbose':-9})
    for g in range(70):
        us=es.ask(); es.tell(us,[cost(u) for u in us])
    x=lo+es.result.xbest*(hi-lo); I=info(mk(x)); xprev=x
    print(f"D {D}: xS {I['xS']:.2f} zS {I['zS']:.3f} margin {min(I['comx']-I['x0'],I['x1']-I['comx']):+.3f} (rear {I['comx']-I['x0']:+.2f}) tilt {I['tilt']:.0f} x={np.round(x,2)}",flush=True)
    path.append((D,x.tolist(),min(I['comx']-I['x0'],I['x1']-I['comx'])))
json.dump(path,open('path5.json','w'))
