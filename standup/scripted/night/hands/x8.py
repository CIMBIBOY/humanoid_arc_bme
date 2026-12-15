import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import render, arm
from player_core import load_traj
tr=load_traj('traj/getup_back_v2.npz')
O=(__import__('os').environ['ARC_SCRATCH_DIR'] + '/night/')
render.render(tr,[2.3,2.5],O+'hands_base_side.png',cam=(90,-10))
render.render(tr,[2.3,2.5],O+'hands_base_front.png',cam=(180,-10))
render.render(arm.override(tr,3,1.6,1.9,2.1,3.6,3.9),[2.3,2.5],O+'hands_el16_side.png',cam=(90,-10))
render.render(arm.override(tr,3,1.6,1.9,2.1,3.6,3.9),[2.3,2.5],O+'hands_el16_front.png',cam=(180,-10))
