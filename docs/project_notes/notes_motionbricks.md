# MotionBricks headless G1 notes
- pose ckpt (1.6 GB) was already fully present (not a pointer) when I started; meshes were LFS pointers, `git lfs pull --include=motionbricks/assets/skeletons/g1/meshes/**` worked first try (33 MB).
- Deps: pip --target /var/lib/sim-cache/work/mb_site (pytorch_lightning, vector_quantize_pytorch, colorlog, adam_atan2_pytorch, einx, loguru, torch_einops_utils, einops, torchmetrics...). pip pulled a duplicate torch 2.15/numpy 2.5/nvidia libs into mb_site which would shadow Isaac's torch; I deleted those (torch, torchgen, functorch, triton, nvidia*, cuda*, numpy*). Isaac's own torch is used.
- pynput stubbed in sys.modules (no X display); WASD_controller accepts control_info['key_pressed'] and a fake viewer with .cam (azimuth sets heading).
- Script: mb_demo/gen.py -> mb_demo/g1_qpos.npy (570x36 qpos, 30 fps: root xyz, quat wxyz, 29 joints); mb_demo/render.py (MuJoCo EGL offscreen, worked) -> vids/motionbricks_g1_styles.mp4 (19 s, 1280x720, H.264).
- Schedule: idle 2s, walk 3s, stealth 3s, injured 3s, happy-dance walk 3s, zombie 2s, walk with heading change 2s, idle 1s.
- G1 clip set has NO pick-up/sit/jump object primitive (README gifs for objects are the SOMA skeleton demo). G1 modes: idle, slow_walk, walk, hand/elbow crawl, boxing walk, stealth, injured, crouch stealth, happy dance, zombie, gun, scared walk.
- Inputs are only movement direction, facing direction, and style mode; output is kinematic qpos (no physics, no contact, no hands/object awareness).
