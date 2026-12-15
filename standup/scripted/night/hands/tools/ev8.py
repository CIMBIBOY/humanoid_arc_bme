import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[5] / 'standup/scripted/night/hands')); 
import h6, planedit as PE, numpy as np, hf_lib as H
from multiprocessing import Pool
from player_core import load_traj
h6.Pool=lambda n: Pool(7)
cs=H.conditions(101,20,cal=True)
h6.evalplan('back_v1',load_traj('traj/getup_back_v1.npz'),cs); h6.evalplan('candA9',PE.base(),cs)
