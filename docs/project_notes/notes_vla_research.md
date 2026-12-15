# VLA candidates for G1 + SONIC (web research, 2026-11-25)

## UnifoLM-VLA-0 (github.com/unitreerobotics/unifolm-vla)
- Weights: yes on HF (VLM-Base, VLA-Base, VLA-LIBERO); HF card licence CC BY-NC-SA 4.0. Size UNVERIFIED.
- Embodiment: G1 datasets; hand/gripper, action space, rate, cameras, GPU: not stated (UNVERIFIED).
- Fine-tune: LeRobot v2.1 -> HDF5 -> RLDS; demo count not given.
- Door/handle: not reported (12 task categories, none door).

## UnifoLM-WLA-1.0 (github.com/unitreerobotics/unifolm-wla) - exists
- Weights: UnifoLM-WLA-1.0-Base released (news dated Sep 28); Apache-2.0 per GitHub page (HF card licence UNVERIFIED). ~6B params, ~2,500 h real data (project page).
- Embodiment: G1; "two-finger grippers and multiple five-finger dexterous hands"; Dex1 dataset named; Dex3 not mentioned.
- Action: EE poses, EE joints and lower-body joints, each RVQ-discretised (project page). Rate UNVERIFIED. Inputs: head-left cam, left/right wrist cams, prompt, robot state.
- 64 tasks (54 tabletop, 10 whole-body). Door/handle: not reported. Fine-tune data amount, GPU: UNVERIFIED.
- Output is not SONIC-native; would need an adapter (UNVERIFIED feasibility).

## GR00T N1.7 (github.com/NVIDIA/Isaac-GR00T)
- nvidia/GR00T-N1.7-3B, ~3B, ~6 GB; weights NVIDIA Open Model License, code Apache-2.0; gated Cosmos-Reason2-2B backbone.
- UNITREE_G1_SONIC: full collect/finetune/deploy supported. Action 78-d = 64-d SONIC latent token + 7 L hand + 7 R hand (Dex3 7 DoF), VLA 2.5 Hz, 64x40 latents, SONIC decodes at 50 Hz (local docs).
- Inputs: ego camera, proprio, prompt. Base model has no zero-shot SONIC ability reported; finetune needed: docs say 50-100 teleop demos, 4+ GPUs, 20k steps, batch 32.
- Inference >=16 GB VRAM; ~40 Hz TensorRT on RTX PRO 6000 (LIBERO, batch 1). Finetune 40 GB+/GPU recommended.
- Door/handle: not reported. Community proof-of-concept wsagi/GR00T-N1.7-G1-SONIC: 7 motions, 1 episode each, memorisation only, no door.

## openpi pi0 / pi0.5 (github.com/Physical-Intelligence/openpi)
- Weights yes, Apache-2.0 (+Gemma licence file). Base, DROID (Franka), ALOHA, LIBERO checkpoints. No humanoid/G1 mention.
- Inference >8 GB, LoRA >22.5 GB, full >70 GB. Action space not stated. Door: not reported. Would need full new-embodiment finetune.

## Other: DoorMan (arXiv 2512.01061)
- G1 29 DoF + two 7-DoF three-finger hands (Dex3-like), RGB only (D435i), sim-trained in IsaacLab, joint targets 50 Hz over pretrained WBC, 83% real door opening (80.8-85.8% sim). Code/weights release: UNVERIFIED (not on page). Closest match to our task.

## Recommendation
See final report.
