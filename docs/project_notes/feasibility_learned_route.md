# Feasibility: a learned manipulation policy for G1 + Dex3 + SONIC from AVAILABLE data (no own teleop)

Date: 2026-11-27. One-day study: research plus CPU-only tests. No GPU or Kit jobs, nothing installed, nothing downloaded except
small metadata pages, no commits.

Labels:
- [verified: X] means I read it in file X or at URL X, or measured it here.
- [read] means I read it in a document whose claim I could not check (for example the whitepaper's own results).
- [inferred] means my own reasoning.

Web facts (sections 2 and 3) come from a research subagent's page reads. Their URLs are given. I did not re-fetch every page myself.

## 0. Short answer

1. **Doors (grab the handle) from available data: NOT feasible.**
   - No available dataset has G1 + Dex3 opening a door by grasping the handle.
   - The one G1 + Dex-3 door study (StageACT, 135 demos) is unreleased and avoided grasping the handle.
   - DoorMan releases code and a door generator only, no data or checkpoints. Using it means our own simulated data, which the requirement excludes.
2. **Pick and place: partly feasible, high risk.**
   - Public G1 + Dex3 teleop data exist with permissive licences: NVIDIA Teleop-G1 (1,000 eps), AppleToPlate (402), Unitree G1_Dex3_* (~200-300 eps per task), Humanoid Everyday G1.
   - They are upper-body joint space. They fit the **already-trained `REAL_G1` slot of GR00T N1.7**, not the untrained SONIC-token slot.
   - Execution goes through SONIC `upper_body_position` + velocity, or Decoupled WBC.
   - The scenes and objects are not ours, and closed-loop grasp quality on Dex3 is unknown.
3. **GR00T 2 / Turbo: not released.** Only "Code Available in December" on NVIDIA's page. Even when released:
   - its G1 data is gripper, not Dex3;
   - Turbo runs on a Thor, while we have an Orin NX;
   - few-shot adaptation needs our own robot episodes.
4. **CPU test.** A planned reach sent as a SONIC whole-body reference (token path) tracks the hand ~30 % better than `upper_body_position` **during motion**: lookahead removes ~0.1 s of lag. The **steady-state offset is identical** (0.9-1.4 cm hand, 2-6 deg; same joint offsets). The token path is not a fix for SONIC's arm offsets.

---

## 1. What the public SONIC release gives

Repo checkout: GR00T-WholeBodyControl at commit 1e1ec4f (2026-11-02).

| Item | Released? | Evidence |
|---|---|---|
| Encoder + decoder ONNX (release, low_latency, sonic_v1_1) | yes. The 64-d latent is FSQ-quantised. I probed the output on CPU: steps of 0.0625, 13-27 levels per dim. | [verified: gear_sonic_deploy/policy/{release,sonic_v1_1}/model_{encoder,decoder}.onnx; the probe is in this study] |
| PyTorch training checkpoints (`sonic_release/last.pt`, `sonic_v1_1/last.pt`, `low_latency/last.pt`) on HF nvidia/GEAR-SONIC | yes (listed) | [verified: README.md "Released Files"] |
| Training code: PPO in Isaac Lab, universal-token encoders G1 / teleop / SMPL (+ SOMA), FSQ, one decoder, "train from scratch or finetune" | yes, since 2026-04-10 | [verified: README News; gear_sonic/train_agent_trl.py; docs/source/user_guide/training.md] |
| Training compute | "64+ GPUs recommended; single node (8 GPU) works but is significantly slower" | [verified: training.md] |
| Training data format | motion_lib PKL (joblib), converted from BONES-SEED G1 CSV, plus an optional smpl_joints (T,24,3) field | [verified: training.md; new_embodiments.md:290-314; gear_sonic/data_process/*.py] |
| Training data | BONES-SEED (bones-studio/seed): 142,220 motions, about 288 h, SOMA BVH plus G1 MuJoCo CSV, NL annotations. It is "a large subset of SONIC training data". | [verified: docs/source/user_guide/training_data.md] |
| Retargeting human to G1 | Not in this repo. It points to NVIDIA soma-retargeter (it made the BONES-SEED G1 CSVs) and GMR. The SMPL encoder takes human SMPL joints directly, so no retargeting is needed on that path. A single-RGB-camera path exists: GEM-X, then SOMA to SMPL, then the `smpl` encoder (mode 2). | [verified: new_embodiments.md:325-345; tutorials/live_camera_teleop.md:3-56] |
| Deploy inputs that produce the token | **All inputs go through the encoder.** g1 mode 0 takes 10 future frames x 29 joints at 0.1 s spacing, joint velocities and anchor orientation. teleop mode 1 takes lower-body joints plus a VR 3-point head/wrist target (position + orientation). smpl mode 2 takes 10 SMPL frames plus wrist joints. `upper_body_position` is NOT a separate path: it overwrites the 17 upper-body joints in the g1-mode reference frames (the same value in every future frame, velocity 0). | [verified: policy/release/observation_config.yaml; g1_deploy_onnx_ref.cpp ~743-802] |
| Direct token input (bypasses the encoder) | ZMQ protocol v4 "token-only streaming", field `token_state` sent straight to the decoder. A SONIC-latent VLA uses this. | [verified: zmq_endpoint_interface.hpp:82-85, 394-414, 677-757] |
| Whole-body reference stream | zmq_manager STREAMED_MOTION: pose topic with joint_pos and joint_vel [N,29], body_quat and frame_index. It has no root position field. | [verified: Opus review 1 in CONTINUE_HERE.md; zmq_manager.hpp] |
| Teleop to LeRobot data pipeline for VLA training | yes: `launch_data_collection.py`, `run_data_exporter.py`, `process_dataset.py`. The action label `action.motion_token` = the deploy's own encoder output during teleop (`token_state`). Also stored: `teleop.smpl_joints/smpl_pose`, ego video, state. | [verified: run_data_exporter.py:662-665; features_sonic_vla.py:107-120, 264-309; tutorials/vla_workflow.md] |
| Licences | Code is Apache-2.0. Weights are under the NVIDIA Open Model License, which allows commercial use with attribution and the Trustworthy-AI terms. | [verified: LICENSE; README "License"] |

Consequence [inferred]: to label any external motion with SONIC tokens, run it through one of the three encoders offline. G1 joint trajectories go to g1 mode. Human SMPL goes to smpl mode. Head plus wrist 6-DoF goes to teleop mode. This is exactly how NVIDIA's own teleop data get their labels. So the token action space does not block the use of external data. The open questions are whether the data exist and whether they fit the task.

## 2. GR00T 2 / GR00T 2 Turbo availability

**Status (2026-11-27): GR00T 2 and Turbo are NOT released.** No weights, no code, no fine-tune scripts.
- The NVIDIA page says "Code Available in December" and gives no repo link. It does not mention weights or a licence [verified: https://research.nvidia.com/labs/gear/gr00t-2, fetched by me].
- A secondary news site says the weights for both GR00T 2 and Turbo come "in December" and that no licence is published [subagent, verified: https://www.humanoidsdaily.com/news/nvidia-gr00t-2-world-action-model-corl-2026; not an NVIDIA source].
- There is no GR00T 2 repo in NVIDIA, NVlabs, NVIDIA-Omniverse or nvidia-isaac, and no GR00T 2 model on HF nvidia [subagent, verified: GitHub search API; https://huggingface.co/api/models?author=nvidia&search=GR00T].
- Isaac-GR00T has a branch `codex/n2-action-expert` (work in progress; content not inspected).
- Latest Isaac-GR00T release: n1.7-release (2026-04-18), plus n1.6.1 (2026-04-23) [subagent, verified: GitHub releases API].
- **Released from GR00T 2:**
  - the whitepaper;
  - **nvidia/PhysicalAI-Human-1M-100K**: 100k h of egocentric human video, CC BY 4.0, LeRobot v3.0, 21 hand keypoints per hand plus 6-DoF head pose plus language [verified: research page; subagent: HF card];
  - the GEAR UMI / DexUMI / Neck hardware designs.
  - The 23.5k h of teleop data, including the 275 h of G1, and UMI-10K are not stated as released.
- Even if the weights arrive in December, before our 2026-12-09 deadline, there is no time to adapt them [inferred]. The G1 part of GR00T 2 uses a gripper, not Dex3, and Turbo needs a Thor-class GPU onboard or an off-board 5090.

What the whitepaper says matters for us [read: gr00t2_whitepaper.pdf]:
- **G1 data in GR00T 2:** "Unitree G1 (gripper)", 57.7k episodes, 275 h (1.3 % of the teleop mixture; Tab. 11, p. 62). It is a gripper, not Dex3.
- **Turbo on the G1:**
  - Its action space is SONIC tokens plus **gripper widths**, chunks of 1.6 s at 1 Hz (H.1, p. 109).
  - S1 runs on a **Jetson AGX Thor** and S0 (SONIC) on a Jetson Orin NX (p. 13 fig. 9 caption region, line "S1 runs onboard on an NVIDIA Jetson AGX Thor, and S0 runs onboard on an NVIDIA Jetson Orin NX").
  - Our robot has a Jetson Orin NX only [verified: humanoid_arc_bme/docs/robot-inventory.md:4]. Turbo would therefore have to run off-board. The whitepaper gives 38 ms median latency for Turbo on G1 on an RTX 5090, and 124 ms on Thor (4.6, Fig. 19, p. 23).
- **Loco-manipulation post-training data were all whole-body teleop:**
  - popcorn: 1,500 episodes / 17 h;
  - table clean-up: 3,995 episodes;
  - ground pick-up: 3,402 episodes;
  - tabletop pick: 3,292 episodes;
  - spill: 292 episodes / 3 h (H.2, p. 110).
  - Results with SONIC as S0 (Tab. 25): GR00T 2 Turbo averages 80.8 %. **GR00T 1.7 on the same data: 62.5 %** (popcorn 83.3, clean-up 73.3, ground pick 50.0, spill 43.3).
- **Synthetic data:** they did not plan new motions. They replayed the recorded teleop motions through SONIC in sim and fitted the scene with CMA-ES. That gave 250k episodes / 1,000 h. Co-training took OOD tabletop pick-and-place from 6.7 % to 63.3 % (Turbo) or 40.0 % (N1.7) (H.3, Tab. 26).
- **"Few-shot 1 / 5 episodes":**
  - It applies to the **pretrained GR00T 2 on Dexter** (Tianji arms + Sharpa hands), whose embodiment is in pretraining. The 50 tasks were chosen among tasks the model learns with five episodes.
  - Rank-32 LoRA, "one run fits on a single RTX 5090 and takes about 30 minutes". Results: 40 % zero-shot, 71 % 1-shot, 95 % 5-shot (A.3, p. 41).
  - It is not shown for a humanoid with SONIC tokens, nor for an embodiment absent from pretraining (G1 + Dex3 is absent).
- **Learning without teleop (4.4, B.x):**
  - Human glove/tracker demos, UMI and DexUMI work, but always co-trained with **task-agnostic play data from the target robot**, which specify the embodiment. The DexUMI exoskeleton is the exception: it replicates the hand.
  - Human to sim to real: one human video per task, reconstructed to sim, RL, then data. It was shown on Sharpa hands, not on a humanoid.
  - All of it relies on NVIDIA's devices and pipelines and on the WAM's video prediction.
- **Doors:** the whitepaper mentions doors only as a skill tag in UMI-10K ("articulated: drawers, lids, zippers, box flaps, doors...", C.2). There is no door-opening result on any robot.
- **RL post-training:**
  - GRPO with CPS noise on the real robot, residual RL (SAC, HIL-SERL style), and a DreamDojo world model.
  - Infrastructure: H100/GB300 for optimisation plus L40/L40S for simulation (F, K.2.3).
  - The basis of the GRPO recipe came from an AutoRL agent that iterated in simulation for about 35 days (4.1).
- **Pretraining compute:** 1,024 GB300 GPUs (K.2.1).

## 3. Datasets

### Key local finding: the base GR00T N1.7 already has a trained G1 + 7-DoF-hand embodiment
- `real_g1_relative_eef_relative_joints` (tag `REAL_G1`, projector slot 25) is in the base checkpoint's processor_config and statistics.
  - State: wrist EEF 9-d x2, left/right hand 7, left/right arm 7, waist 3.
  - Action (horizon 40): the same plus `base_height_command` 1 and `navigate_command` 3.
  - [verified: hf_models/nvidia__GR00T-N1.7-3B/{processor_config,statistics,embodiment_id}.json; Isaac-GR00T/getting_started/policy.md:42,56 "use for zero-shot inference on datasets that match the pretrained embodiment"]
- Slot 25 is among the slots the pretraining mixture used (24-27) [verified: CONTINUE_HERE.md Opus review 5]. A 7-DoF hand on a G1 is Dex3 [inferred].
- The action is upper body plus a velocity command: this is the Decoupled-WBC interface of GR00T N1.5/N1.6. It maps directly onto:
  - Decoupled WBC (our X4 port: arm tracking better than SONIC);
  - or SONIC `upper_body_position` (waist 3 + arms 14) plus the planner velocity [inferred].
- It does NOT use SONIC tokens. Unlike `UNITREE_G1_SONIC`, the slot is trained.

### Candidate datasets

The subagent checked the pages; key ones were re-checked by me where marked. "Map" says how each dataset turns into an action we can execute.

| Dataset | Embodiment / hands | Size, licence, format | Episodes, tasks | Source | Door w/ handle grasp? | Map to our action space |
|---|---|---|---|---|---|---|
| **nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1** | G1, "Tri-fingers" (Dex3-like) | ~400 MB, **CC BY 4.0**, LeRobot + mp4, 43-D joint state/action, 20 fps | 1,000 traj.; 4 fruit pick-and-place tasks | real teleop | no | (c) Decoupled WBC / `REAL_G1` directly. (b) SONIC upper_body_position from the 17 waist+arm joints. Tokens via the g1-mode encoder with a standing lower body. [verified by me: HF README] |
| nvidia/GR00T-N1.7-AppleToPlate | G1 43-DoF (Dex3 inferred) | ~1 GB, CC BY 4.0, LeRobot | 402 eps, apple to plate | real teleop (XR) | no | as above [subagent] |
| **unitreerobotics/G1_Dex3_*** (13 sets: PickApple/Bottle/Charger/..., BlockStacking, Pouring, ToastedBread, ...) | G1 + **Dex3** | 3-9 GB each, **Apache-2.0**, LeRobot v2.0/2.1, 30 fps | ~200-300 eps each | real teleop | no | 28-D = 14 arm + 14 hand joints, waist fixed: (b)/(c) directly. Tokens via the encoder (waist = default). [subagent: HF cards] |
| **Humanoid Everyday (G1 part)** | G1 + Dex3-1 | ~1 TB LeRobot (G1 "lite" 3.85 GB / 4.06k eps), **MIT** | ~10.3k traj. over 260 tasks (G1+H1), 40 eps/task, includes loco-manipulation and articulated objects | real teleop | not confirmed: check its task list | 28-D arm+hand; legs only in state: (b)/(c) [subagent] |
| unitreerobotics/G1_WBT_{Inspire,Brainco,Dex1}_* (~60 sets: fridge, dishwasher, washing machine, cabinet, ...) | G1, **not Dex3** (Inspire 6, BrainCo 6, Dex1 gripper) | 6-9 GB each, Apache-2.0, LeRobot v3.0 | 200-300 eps each, whole-body loco-manipulation | real teleop | appliance doors possible, not confirmed | whole-body: legs+waist 15, arms 14, base command 4. Arms and base map; hands need retargeting from 6-DoF to Dex3 (different kinematics) [subagent] |
| nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL | G1 29-DoF + 7-DoF hands | 288 GB, **CC BY-NC 4.0**, PKL + USD | ~36k motions: pick from table/ground, sit, stairs. No doors. | synthetic video, then 4D HOI reconstruction, GMR, and **realized with a SONIC tracking policy** in Isaac Lab | no | (a) closest to a SONIC reference (whole-body + object trajectory), so tokens via the g1 encoder. Non-commercial. [subagent] |
| nvidia sim G1 sets (g1_locomanip_dataset 478 MB; E2E AppletoPlate sim 80.6 GB; Arena-G1-*; G1-Factory) | G1 43-DoF | CC BY 4.0 / Apache-2.0 | 100 - 2,500 eps; pick, navigate, place | Isaac sim / mimic generation by NVIDIA | no | upper-body joints + navigate/base height: matches `REAL_G1` [subagent] |
| wsagi/SONIC-VLA-* + wsagi/GR00T-N1.7-G1-SONIC | G1 SONIC tokens | small | 7 motions x 1 ep (dance, squat, walk) | mocap to SONIC | no | the **only public UNITREE_G1_SONIC-format data**. Useless for manipulation. |
| **StageACT** (arXiv 2509.13200) | G1 + Dex-3 | not released | 135 door demos | teleop | **no**: pressed the lever with the fist because the Dex-3 fingers were unreliable in the handle gap | n/a [subagent: arXiv html] |
| **DoorMan** (NVlabs/GR00T-VisualSim2Real, branch doorman) | G1 43-DoF | Apache-2.0 **code only**, no checkpoints, no data | sim RL teacher-student + procedural doors | own sim generation | (pregrasp + finger primitive; details unverified) | It is a generator. Using it = our own simulated data, which the user's requirement excludes as demonstration data. |
| Door data on other robots: AgiBotWorld-Beta task 714 (AgiBot gripper, 170 eps, non-commercial), RB-Y1 open_door_mobile (154 eps, Apache-2.0), iCub sim (50), Stretch nyu_door_opening, TIAGo, Digit, RoboCasa Panda doors, adroit door | not G1, mostly grippers | various | 50-170 eps each | teleop / sim | grippers, not Dex3 | Only usable as cross-embodiment co-training. Retargeting gripper to Dex3 and their arm to G1 is not meaningful at the joint level. A model would have to transfer from video, which is GR00T 2-style and not available. |
| adamraudonis/DoorBench | kinematic skeleton | 1.53 GB, MIT, MJCF/USD | 1,000 procedural doors with handle types | procedural | reference hand motions | assets for evaluation, not robot demonstrations |
| BONES-SEED | human mocap + G1 CSV | 114 GB, gated custom licence | 142k motions; "Interactions" 14.6k incl. pick-and-place, some door opening | mocap | the human opens a door, but there is no object, no fingers, and no scene | (a) G1 CSV, then the g1-mode encoder, gives tokens of whole-body motion only (no hands, no visual context) |
| AMASS / LAFAN1 / OMOMO (+ G1 retargets on HF) | human | AMASS and LAFAN1 non-commercial (no NN training for commercial use) | body motion | mocap | no | (a) tokens via the SMPL or g1 encoder; licence-blocked for commercial use |
| Human-1M-100K (NVIDIA), EgoDex (Apple, CC BY-NC-ND), HOT3D (NC hand labels), PH2D | egocentric human | 100k h CC BY 4.0 (Human-1M) | in-the-wild manipulation; doors appear in the human data | human video + head pose + 3D hand keypoints | human doors, no robot | in principle (a) via SONIC's **teleop encoder** (head + 2 wrist 6-DoF), plus Dex3 retargeting from 21 keypoints. Camera, body and scene all differ from the robot. GR00T 2 bridges this with video prediction and target-robot play data; N1.7 has neither [inferred] |

### Bottom line on data [inferred from the table]
- **Door opening with a grasped handle on G1 + Dex3: no available dataset fits.** The only G1+Dex3 door demos (StageACT) are unreleased and deliberately did not grasp the handle. DoorMan is a sim generator, not data. All other door data are other robots with grippers.
- **Pick and place on G1 + Dex3: yes, there is real data.** Teleop-G1 (1,000 eps), AppleToPlate (402), Unitree G1_Dex3 (~13 x 200-300) and Humanoid Everyday G1 (MIT) are all permissive. They are upper-body joint space, which matches N1.7's pretrained `REAL_G1` slot, not the SONIC token slot. Their scenes, cameras and objects are not ours.

## 4. Fine-tune routes vs our compute

Compute here:
- one RTX 5090, 32 GB [verified: nvidia-smi];
- on the robot, a Jetson Orin NX [verified: robot-inventory.md].

GR00T N1.7 [verified: Isaac-GR00T README.md:134-136, getting_started/hardware_recommendation.md:43-56]:
- Inference needs at least 16 GB. We measured a 6.4 GB peak and 0.048 s per call [verified: notes_gr00t_setup.md].
- For fine-tuning, the docs say "Minimum: 1 GPU with 40 GB+ VRAM". The default (projector + diffusion head, LLM frozen) keeps "peak VRAM under ~35 GB per GPU". `--tune-llm` or `--tune-visual` needs 80 GB+.
- I found no LoRA option in gr00t/configs or gr00t/experiment (grep).
- **On the 32 GB RTX 5090 the default fine-tune is marginal** [inferred]. It probably needs a smaller per-step batch with gradient accumulation and/or bf16 optimiser tricks. It is untested.
- The base checkpoint's `unitree_g1_sonic` slot (projector index 11) is untrained: std 0.020, zero biases. So every SONIC behaviour must come from the fine-tune [verified: CONTINUE_HERE.md Opus review 5; notes_gr00t_setup.md].

Data needed for N1.7 + SONIC, from NVIDIA's own numbers:
- VLA workflow tip: "at least 50-100 demonstrations of the target task" [verified: docs/source/tutorials/vla_workflow.md].
- Real G1 benchmark [verified: Isaac-GR00T/examples/GR00TWholeBodyControl/README.md]:
  - Walk-to-table pick-up: about 18k episodes over about 50 objects, 60k iterations at batch 256, 73.6 % (159/216).
  - Single task (soda can to trash): about 150 episodes, 20k iterations at batch 32, 66.7 % (8/12).
  - Hardware: an in-house UMI-style gripper, not Dex3.
- GR00T 2 whitepaper: N1.7 on 1,500 popcorn episodes reached 83.3 %, and on 292 spill episodes 43.3 % (Tab. 25) [read].
- Estimate [inferred]: 20k steps x batch 32 is 640k samples. At an unknown 5090 throughput this is probably 1-3 days if the default fine-tune fits at all. Those 150-1,500 episodes would have to be **G1 + SONIC-token + Dex3 + ego-camera** demonstrations of door opening and pick-and-place. Section 3 says whether any exist.

RL post-training as in GR00T 2:
- It needs the GR00T 2 weights, many robot or sim rollouts, and a cluster: H100/GB300 plus L40S (F, K.2.3) [read].
- Residual RL on a frozen base policy is smaller. It still needs a base policy that already roughly does the task, plus a reward and rollouts. That means our simulator, which is outside "available demonstrations" but is not itself demonstrations [inferred].
- Not feasible in 2 weeks on one 5090 without a working base policy [inferred].

## 5. CPU test: planned reach, token path vs upper_body_position

### Files and reproduction
- Script: `/var/lib/sim-cache/work/scratch_exp/feasibility/token_reach.py`. It reuses the X2 port `scratch_exp/x2/sonic_mj.py`: the real encoder/decoder ONNX on onnxruntime CPU, NVIDIA scene_43dof.xml, 200 Hz physics, deploy kp/kd.
- Results: `res_{chest,low}_{release,sonic_v1_1}.json` and `log_*.txt` in the same folder.
- Reproduce (about 16-26 s each): `SUMO_PY=/var/lib/sim-cache/work/sumo_test/sumo/.pixi/envs/default/bin/python3; cd /var/lib/sim-cache/work/scratch_exp/feasibility; nice -n 10 $SUMO_PY -I token_reach.py --variant release --out res_chest_release.json`. Add `--ahead 0.35 --dy -0.05 --dz -0.35` for the low target.

### What it does
1. **Reference.** It plans a kinematic right-hand reach from SONIC's default standing pose:
   - "chest" target: 0.30 m ahead of the pelvis, at right-shoulder y, z = shoulder - 0.10 m. That is pelvis frame (0.30, -0.10, 0.19), about door-handle height (~1.0 m world). It is 0.32 m from the shoulder.
   - "low" target: (0.35, -0.15, -0.06), table height, 0.50 m from the shoulder.
   - Motion: min-jerk in task space over 2 s, then a 3 s hold.
   - IK: damped least squares on the 7 right-arm joints of the same MuJoCo model, with the pelvis fixed.
   - Max IK residual: 1.3 cm (chest) and 3.8 cm (low; the arm alone is short, the waist is not used). The reference point is FK of the planned joints, so the reference itself is consistent.
2. **Four ways to feed that plan to SONIC.** All of them pass through the 64-d token, because the deploy has no other path (section 1):
   - `ub50`: `upper_body_position` semantics. The current planned 17 joints are written into all 10 future frames, velocity 0, updated every 20 ms.
   - `ub20`: the same at 20 Hz, our stack's rate.
   - `stream`: STREAMED_MOTION semantics. 10 future frames 0.1 s apart (0-0.9 s lookahead) and the plan's joint velocities.
   - `replay`: the tokens recorded in `stream`, replayed open loop as a VLA would send them (protocol v4).
   - Each mode is also run with a 40 N lateral push on the torso for 0.5 s during the reach (`*_push`).
3. **Measurement.**
   - Tool point = right_wrist_yaw_link + 0.10 m along its x. Its position error vs the plan is measured in the pelvis frame, and the hand orientation error in degrees.
   - Lag: the time shift that minimises the error during the move.
   - The 7 right-arm joint errors averaged over the last 1 s of the hold.

### Results (N = 1 per cell; the sim is deterministic)

| target / variant | mode | move rms (cm) | move max (cm) | lag (s) | hold err (cm) | hold ori (deg) | R-arm joints within 0.02 / 0.05 rad (of 7) | max tilt (deg) |
|---|---|---|---|---|---|---|---|---|
| chest / release | ub50 | 2.65 | 4.38 | 0.12 | 1.33 | 6.2 | 1 / 2 | 1.4 |
| | ub20 | 2.93 | 4.89 | 0.12 | 1.34 | 6.3 | 1 / 1 | 1.4 |
| | stream | **1.91** | **2.64** | 0.04 | 1.33 | 6.2 | 1 / 2 | 1.4 |
| | replay | 1.91 | 2.64 | 0.04 | 1.33 | 6.2 | 1 / 2 | 1.4 |
| | ub50_push | 2.88 | 4.59 | 0.12 | 1.26 | 6.2 | 1 / 2 | 5.6 |
| | stream_push | 2.07 | 2.98 | 0.04 | 1.27 | 6.1 | 1 / 1 | 6.2 |
| | replay_push | 2.27 | 3.21 | 0.04 | 1.33 | 6.5 | 1 / 2 | 8.7 |
| chest / v1.1 | ub50 | 1.73 | 2.90 | 0.06 | 0.90 | 2.2 | 2 / 7 | 4.2 |
| | ub20 | 1.96 | 3.28 | 0.08 | 0.91 | 2.2 | 2 / 7 | 4.2 |
| | stream | **1.16** | **2.09** | 0.00 | 0.93 | 2.2 | 2 / 7 | 4.2 |
| | stream_push / replay_push | 1.34 / 1.34 | 2.15 / 2.11 | 0 / 0 | 0.91 / 0.92 | 2.0 / 2.1 | 3 / 7, 2 / 7 | 5.6 / 5.7 |
| low / release | ub50 | 0.83 | 1.34 | 0.04 | 1.07 | 5.1 | 1 / 3 | 1.6 |
| | stream | 0.82 | 1.45 | 0.00 | 1.08 | 5.1 | 1 / 3 | 1.6 |
| | stream_push / replay_push | 1.13 / 1.08 | 1.91 / 1.54 | 0 / 0 | 1.22 / 1.06 | 5.3 / 4.7 | 2 / 4, 2 / 3 | 6.6 / 10.0 |
| low / v1.1 | ub50 | 1.51 | 2.25 | 0.10 | 1.43 | 2.2 | 1 / 3 | 4.2 |
| | stream | **1.03** | **1.46** | 0.04 | 1.43 | 2.2 | 1 / 3 | 4.2 |
| | stream_push / replay_push | 1.15 / 1.18 | 2.11 / 2.17 | 0.02 / 0.04 | 1.37 / 1.45 | 2.0 / 2.1 | 1 / 3, 1 / 3 | 6.1 / 5.6 |

No falls in any of the 28 runs. Joint errors at the hold are the same in every mode for a given target and variant, to about 0.005 rad. Examples:
- chest/release: elbow -0.14, wrist yaw +0.16, shoulder roll -0.12 rad;
- low/v1.1: shoulder yaw +0.12, wrist pitch +0.12 rad.

### What it shows [verified: the result files above]
1. **Steady state: the token path does not beat `upper_body_position`.** The hold error is identical (0.9-1.4 cm, 2-6 deg) and so are the joint offsets. Only 1-3 of 7 arm joints are within 0.02 rad in every mode. This agrees with the earlier Isaac result for the `upper_body_trajectory` patch (static rms 0.242 vs trajectory 0.237 rad).
2. **Transient: lookahead plus velocity (stream) helps.**
   - In 3 of 4 cases, move rms error drops 0.5-0.7 cm (28-33 %), max error drops 0.8-1.7 cm, and lag drops from 0.06-0.12 s to 0-0.04 s.
   - The fourth case (low/release, a slow-ending reach) shows no change.
   - 20 Hz updates are slightly worse than 50 Hz.
3. **Open-loop token replay** (what a perfect imitation policy would send) tracks as well as running the encoder live. This holds even under a 40 N push: move rms within 0.2 cm. Pelvis tilt peaks are higher, though: 8.7 vs 6.2 deg and 10.0 vs 6.6 deg for release. In g1 mode the encoder's only feedback is the anchor orientation, and the decoder closes the balance loop itself.
4. **Hand position is tracked much better than the joint numbers suggest.** Joint offsets of 0.10-0.16 rad partly cancel at the hand: in free air the hand is within 0.9-1.4 cm of the plan. So "7 of 16 joints within 0.02 rad" overstates the hand-space error of SONIC in this MuJoCo port [inferred: SONIC is trained with body-position rewards, per training.md metrics `body_pos_err`].

### What it does NOT show
- It does not show that a learned policy can produce good tokens from images. It only shows that the decoder executes encoder-made tokens well. The tokens here are the encoder's image of a perfect plan, so this is an upper bound for an imitation policy trained on encoder-labelled data.
- No contact or load. The door's 31 kg / ~7 Nm hinge, a grasped object and finger contact are absent. Earlier Isaac runs show that contact is where SONIC's arm behaviour breaks down (CONTINUE_HERE: drag, slip, falls in wrist mode).
- It is a CPU port, not the TensorRT deploy. The port was not cross-checked bit-for-bit (X2 notes). It runs in MuJoCo, not Isaac; Isaac gave about 2x worse tail arm errors in X2.
- Standing only. No planner, no walking, no hands. N = 1 per cell. Two targets and one push.
- The hand-space numbers do not transfer to the real robot without a hardware test.

## 6. Verdict: ranked routes

Effort is in working days for one person. "Compute" means our one RTX 5090 (32 GB) unless stated otherwise.

| Rank | Route | Data source | Effort | Compute | Risk | 2-week call |
|---|---|---|---|---|---|---|
| 1 | **N1.7 `REAL_G1` (pretrained slot) for pick-and-place.** Step 1: zero-shot sim test. Step 2: short fine-tune on public G1+Dex3 data. Execute arms+waist via SONIC `upper_body_position` + velocity, or Decoupled WBC. | Teleop-G1 (1,000 eps, CC BY 4.0) + AppleToPlate (402) + optionally Unitree G1_Dex3_* (Apache-2.0) | zero-shot plumbing test 1 d; data conversion/stats 1-2 d; fine-tune 1-3 d (VRAM marginal: docs say 40 GB min); sim eval 1-2 d | 5090 (fine-tune fit unverified); inference 6.4 GB peak measured | **high**: scene, camera and objects differ from the datasets (fruit-to-plate only); the closed-loop grasp precision of N1.7 on Dex3 is unknown; sim eval needs our Isaac scene with the same head camera | **CONDITIONAL GO as a time-boxed side track (≤4 days)**, only for "basic pick and place", only after the scripted pick path is safe. Kill it if zero-shot + fine-tune give <30 % in sim by day 4. |
| 2 | N1.7 `UNITREE_G1_SONIC` (untrained slot) fine-tuned on public data converted to tokens: G1 joints to the g1-mode encoder, offline on CPU | same G1+Dex3 sets, re-labelled with tokens | +1-2 d on top of route 1 for token conversion | 5090; a 4+ GPU recommendation for 20k steps | **higher than 1**: the slot starts from random init; NVIDIA used 150-18k task-specific SONIC-teleop eps; converted standing-arm data adds no whole-body skill over route 1 | **NO-GO** for 2 weeks (route 1 gets the same data with a pretrained head). Revisit only if whole-body (walk + reach) data appear. |
| 3 | Learned **door opening** from available data, any model | none fits (section 3) | n/a | n/a | requirement-blocking | **NO-GO.** No G1+Dex3 handle-grasp door dataset exists. Cross-embodiment door data (grippers) would need GR00T 2-style transfer, which is not available. DoorMan-generated data = our own sim, excluded by the requirement. |
| 4 | Human/egocentric video (Human-1M-100K, BONES-SEED doors) through SONIC's teleop/SMPL encoders to tokens, then N1.7 | Human-1M-100K (CC BY 4.0), BONES-SEED (gated) | 2-4 weeks research | 5090 + large data download (TB-scale) | very high: no robot play data from us, no video-prediction model; GR00T 2 needed both | **NO-GO** in 2 weeks; research topic. |
| 5 | Wait for GR00T 2 / Turbo weights ("December") | GR00T 2 pretraining (G1 gripper data, 275 h) + 1-5 own episodes (LoRA, 30 min on a 5090 per the whitepaper) | unknown; release date unconfirmed | 5090 offboard (38 ms Turbo latency on a 5090, Fig. 19 p. 23); our Orin NX cannot host Turbo | few-shot needs OUR robot episodes (teleop), which violates "no own teleop"; G1 slot is a gripper, not Dex3; no door results | **NO-GO for the deadline.** Track the release; reconsider after 2026-12-09. |
| 6 | RL post-training (GRPO / residual RL / world model) | needs a base policy + rollouts | weeks | cluster-class (H100/GB300 + L40S) | very high | **NO-GO.** |

**Recommendation for the next 2 weeks [inferred]:**
- Keep the planned/scripted door skill (the current pull/push work) as THE door route. No available-data learned route exists for doors with a handle grasp.
- Spend at most ~4 days on route 1 for pick-and-place, and only if the user agrees to the download. Teleop-G1 is ~0.4 GB and AppleToPlate ~1 GB, both above the 200 MB limit ⇒ ask the main session first.

**Exact next step:**
1. Ask the main session for approval to download nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1 (~400 MB, CC BY 4.0, 1,000 eps).
2. Then run the base N1.7 with `--embodiment-tag REAL_G1` (no fine-tune) on 5-10 of its episodes, open loop, on the GPU. Compare predicted vs recorded arm/hand actions; this is NVIDIA's own suggested check: "open-loop robot joint trajectory matching".
3. If the open-loop error is plausible (e.g. <0.1 rad on the arms over the 40-step chunk), wire `REAL_G1` actions into the sim with SONIC `upper_body_position` + velocity (or Decoupled WBC) and try a fruit pick zero-shot.
4. Only then fine-tune.

Steps 2 and 3 need a GPU slot (not done here, by the CPU-only rule).

**Relevant to the scripted door route, from the CPU test:**
- Prefer the streamed whole-body reference (lookahead + velocity) over `upper_body_position` for planned arm motions. It cuts transient hand error by ~30 % and lag from ~0.1 s to ≤0.04 s.
- It does not change the steady-state offset (~1-1.4 cm in free air in MuJoCo). The closed loop on the measured hand stays necessary.
