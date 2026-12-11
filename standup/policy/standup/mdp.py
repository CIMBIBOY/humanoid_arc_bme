"""MDP terms for the G1 get-up env (Isaac Lab 3.0, quaternions x,y,z,w)."""

from __future__ import annotations

import os

import math
from collections.abc import Sequence

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from . import robot_params as P


def _t(x):
    return x.torch if hasattr(x, "torch") else x


# ------------------------------------------------------------------ action: smoothed joint targets + assist force
class SmoothJointPositionAction(JointPositionAction):
    """q_target = q_prev + ema * (default + scale * clip(a) - q_prev), clamped to the joint limits.

    Also applies the curriculum's upward assist force on the torso (HoST style): F = c * m * g * clip((0.75 - z)/0.25, 0, 1),
    c = env.assist_scale (starts at cfg.assist_init, lowered by the curriculum to 0). Zero assist at evaluation."""

    cfg: "SmoothJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._prev = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
        self._init = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        lim = self._asset.data.joint_pos_limits.torch[0, self._joint_ids]
        self._lo, self._hi = lim[:, 0] + 0.02, lim[:, 1] - 0.02
        for n, (lo, hi) in ({} if os.environ.get("STANDUP_NO_TARGET_LIMITS") else P.TARGET_LIMITS).items():
            k = P.JOINTS.index(n)
            self._lo[k] = max(float(self._lo[k]), lo)
            self._hi[k] = min(float(self._hi[k]), hi)
        self._torso = self._asset.find_bodies("torso_link")[0][0]
        self._pelvis_ids = self._asset.find_bodies("pelvis")[0]
        self._mass = float(self._asset.data.body_mass.torch[0].sum())
        env._standup_jids = list(self._joint_ids)
        if not hasattr(env, "assist_scale"):
            env.assist_scale = cfg.assist_init
        self._env = env
        self._force = torch.zeros(self.num_envs, 1, 3, device=self.device)
        # latency randomisation: envs with _delayed=True apply the previous control step's target (20 ms late)
        self._delayed = torch.rand(self.num_envs, device=self.device) < cfg.delay_prob
        self._applied = self._prev.clone()
        print(f"[standup] robot mass {self._mass:.2f} kg, {len(self._joint_ids)} actuated joints", flush=True)

    def process_actions(self, actions: torch.Tensor):
        a = torch.clamp(actions, -self.cfg.clip_raw, self.cfg.clip_raw)
        self._raw_actions[:] = a
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        if self._init.any():
            self._prev[self._init] = q[self._init]
            self._applied[self._init] = q[self._init]
            if self.cfg.delay_prob > 0.0:
                n = int(self._init.sum())
                self._delayed[self._init] = torch.rand(n, device=self.device) < self.cfg.delay_prob
            self._init[:] = False
        desired = self._offset + self._scale * a
        tgt = self._prev + self.cfg.ema * (desired - self._prev)
        tgt = torch.max(torch.min(tgt, self._hi), self._lo)
        self._prev[:] = tgt
        if self.cfg.delay_prob > 0.0:
            out = torch.where(self._delayed[:, None], self._applied, tgt)
            self._applied[:] = tgt
            self._processed_actions = out
        else:
            self._processed_actions = tgt
        # assist force
        c = float(getattr(self._env, "assist_scale", 0.0))
        if c > 0.0:
            z = self._asset.data.root_pos_w.torch[:, 2]
            gate = torch.clamp((0.75 - z) / 0.25, 0.0, 1.0)
            self._force[:, 0, 2] = c * self._mass * 9.81 * gate
        else:
            self._force.zero_()
        self._asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self._force, torques=torch.zeros_like(self._force), body_ids=[self._torso], is_global=True
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._init[:] = True
        else:
            self._init[env_ids] = True


@configclass
class SmoothJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = SmoothJointPositionAction
    ema: float = P.ACTION_EMA
    clip_raw: float = P.ACTION_CLIP
    assist_init: float = 0.6
    delay_prob: float = 0.0


# ------------------------------------------------------------------ reset: lying on the floor
def reset_lying(env, env_ids, prone_prob: float = 0.0, joint_noise: float = 0.15, z: float = 0.16,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Robot on its back (pitch -90 deg; prone: +90 deg), random world yaw, +-0.15 rad roll, joints LYING + noise."""
    asset = env.scene[asset_cfg.name]
    n = len(env_ids)
    dev = asset.device
    prone = torch.rand(n, device=dev) < prone_prob
    pitch = torch.where(prone, torch.full((n,), math.pi / 2, device=dev), torch.full((n,), -math.pi / 2, device=dev))
    pitch = pitch + (torch.rand(n, device=dev) - 0.5) * 0.2
    roll = (torch.rand(n, device=dev) - 0.5) * 0.3
    yaw = (torch.rand(n, device=dev) - 0.5) * 2 * math.pi
    # body-frame rotation: first pitch the standing robot onto its back, then roll about the body axis, then world yaw
    q_body = math_utils.quat_from_euler_xyz(torch.zeros_like(roll), pitch, torch.zeros_like(roll))
    q_roll = math_utils.quat_from_euler_xyz(torch.zeros_like(roll), torch.zeros_like(roll), roll)  # spin about long axis
    q_yaw = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    quat = math_utils.quat_mul(q_yaw, math_utils.quat_mul(q_body, q_roll))
    pos = env.scene.env_origins[env_ids].clone()
    pos[:, 2] += z
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)

    jids = env._standup_jids
    jp = asset.data.default_joint_pos.torch[env_ids].clone()
    lying = torch.tensor(P.LYING_ANGLES, device=dev)
    jp[:, jids] = lying + (torch.rand(n, len(jids), device=dev) * 2 - 1) * joint_noise
    lim = asset.data.soft_joint_pos_limits.torch[env_ids]
    jp = torch.max(torch.min(jp, lim[..., 1]), lim[..., 0])
    asset.write_joint_position_to_sim_index(position=jp, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=env_ids)
    if not hasattr(env, "start_prone"):
        env.start_prone = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    env.start_prone[env_ids] = prone


# ------------------------------------------------------------------ helpers
def _robot(env):
    return env.scene["robot"]


def pelvis_z(env):
    return _t(_robot(env).data.root_pos_w)[:, 2] - env.scene.env_origins[:, 2]


def torso_up(env):
    """z component of the torso's up axis (1 upright, 0 lying)."""
    r = _robot(env)
    if not hasattr(env, "_torso_id"):
        env._torso_id = r.find_bodies("torso_link")[0][0]
    q = _t(r.data.body_quat_w)[:, env._torso_id]  # x y z w
    x, y = q[:, 0], q[:, 1]
    return 1.0 - 2.0 * (x * x + y * y)


def pelvis_up(env):
    g = _t(_robot(env).data.projected_gravity_b)
    return -g[:, 2]


def _jpos(env):
    return _t(_robot(env).data.joint_pos)[:, env._standup_jids]


def _jvel(env):
    return _t(_robot(env).data.joint_vel)[:, env._standup_jids]


def standing_mask(env, h=0.65, up=0.85):
    return ((pelvis_z(env) > h) & (torso_up(env) > up)).float()


# ------------------------------------------------------------------ observations (policy uses hardware joint order)
def obs_joint_pos(env):
    return _jpos(env) - torch.tensor(P.DEFAULT_ANGLES, device=env.device)


def obs_joint_vel(env):
    return _jvel(env)


def obs_last_action(env):
    return env.action_manager.get_term("joints").raw_actions


def obs_privileged(env):
    r = _robot(env)
    return torch.cat([
        pelvis_z(env).unsqueeze(-1), torso_up(env).unsqueeze(-1),
        _t(r.data.root_lin_vel_b),
        torch.full((env.num_envs, 1), float(getattr(env, "assist_scale", 0.0)), device=env.device),
    ], dim=-1)


# ------------------------------------------------------------------ rewards
def rew_height(env, target: float = P.TARGET_PELVIS_Z):
    return torch.clamp(pelvis_z(env) / target, 0.0, 1.0)


def rew_upright(env):
    return torch.clamp(torso_up(env), 0.0, 1.0)


def rew_height_fine(env, target: float = P.TARGET_PELVIS_Z, std: float = 0.04):
    return torch.exp(-torch.square((pelvis_z(env) - target) / std)) * (torso_up(env) > 0.8).float()


def rew_stand_pose(env, std: float = 0.6):
    d = torch.sum(torch.square(obs_joint_pos(env)), dim=1)
    return torch.exp(-d / std) * standing_mask(env, 0.55, 0.7)


def rew_still(env):
    jv = torch.sum(torch.square(_jvel(env)), dim=1)
    av = torch.sum(torch.square(_t(_robot(env).data.root_ang_vel_b)), dim=1)
    lv = torch.sum(torch.square(_t(_robot(env).data.root_lin_vel_b)), dim=1)
    return (torch.exp(-jv / 4.0) + torch.exp(-av / 0.5) + torch.exp(-lv / 0.1)) / 3.0 * standing_mask(env, 0.7, 0.9)


def rew_feet_contact(env, sensor_cfg: SceneEntityCfg):
    s = env.scene.sensors[sensor_cfg.name]
    f = torch.norm(_t(s.data.net_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    both = (f > 10.0).all(dim=1).float()
    return both * (torso_up(env) > 0.8).float() * (pelvis_z(env) > 0.6).float()


def pen_torque_norm(env):
    r = _robot(env)
    tau = _t(r.data.applied_torque)[:, env._standup_jids]
    lim = torch.tensor(P.EFFORT, device=env.device, dtype=tau.dtype)
    return torch.sum(torch.square(tau / lim), dim=1)


def pen_torque_saturation(env):
    r = _robot(env)
    c = _t(r.data.computed_torque)[:, env._standup_jids]
    a = _t(r.data.applied_torque)[:, env._standup_jids]
    lim = torch.tensor(P.EFFORT, device=env.device, dtype=a.dtype)
    return torch.sum(torch.abs(c - a) / lim, dim=1)


def pen_joint_vel(env):
    return torch.sum(torch.square(_jvel(env)), dim=1)


def pen_joint_acc(env):
    return torch.sum(torch.square(_t(_robot(env).data.joint_acc)[:, env._standup_jids]), dim=1)


def pen_action_rate(env):
    t = env.action_manager
    return torch.sum(torch.square(t.action - t.prev_action), dim=1)


def pen_joint_limits(env):
    r = _robot(env)
    q = _jpos(env)
    lim = _t(r.data.soft_joint_pos_limits)[:, env._standup_jids]
    out = -(q - lim[..., 0]).clip(max=0.0) + (q - lim[..., 1]).clip(min=0.0)
    return torch.sum(out, dim=1)


def pen_impact(env, sensor_cfg: SceneEntityCfg, threshold: float = 400.0):
    """Large contact forces on any body (impacts, self-collision slams), in units of 100 N above threshold."""
    s = env.scene.sensors[sensor_cfg.name]
    f = torch.norm(_t(s.data.net_forces_w)[:, sensor_cfg.body_ids], dim=-1)
    return torch.sum(torch.clamp(f - threshold, min=0.0), dim=1) / 100.0


def pen_ang_vel(env):
    return torch.sum(torch.square(_t(_robot(env).data.root_ang_vel_b)), dim=1)


# ------------------------------------------------------------------ terminations
def bad_state(env):
    z = pelvis_z(env)
    return (z > 1.3) | torch.isnan(z)


# ------------------------------------------------------------------ curriculum: fade the assist force
def assist_curriculum(env, env_ids, step: float = 0.05, up: float = 0.75, min_gap_steps: int = 48 * 24):
    """At each reset batch: success = pelvis z > 0.70 and torso upright > 0.9 at episode end. EMA of success over
    resets; when it is above `up`, lower the assist by `step` (not more often than every `min_gap_steps` env steps)."""
    if not hasattr(env, "_succ_ema"):
        env._succ_ema = 0.0
        env._last_assist_change = 0
    if env_ids is None or len(env_ids) == 0:
        return {"assist": float(getattr(env, "assist_scale", 0.0)), "succ_ema": env._succ_ema}
    timeouts = env.episode_length_buf[env_ids] >= env.max_episode_length - 1
    ok = ((pelvis_z(env)[env_ids] > 0.70) & (torso_up(env)[env_ids] > 0.9) & timeouts).float().mean().item()
    env._succ_ema = 0.95 * env._succ_ema + 0.05 * ok  # terminated (violent / bad) episodes count as failures
    step_now = env.common_step_counter
    if env._succ_ema > up and step_now - env._last_assist_change > min_gap_steps and env.assist_scale > 0:
        env.assist_scale = max(0.0, env.assist_scale - step)
        env._last_assist_change = step_now
    return {"assist": float(env.assist_scale), "succ_ema": float(env._succ_ema)}


# ------------------------------------------------------------------ r2 additions (anti-kneeling)
def rew_height_sq(env, target: float = P.TARGET_PELVIS_Z):
    """Convex height reward: kneeling (z~0.5) earns ~0.44 of standing instead of ~0.66."""
    return torch.square(torch.clamp(pelvis_z(env) / target, 0.0, 1.0))


def _contact(env, sensor_name, pattern):
    s = env.scene.sensors[sensor_name]
    key = "_cid_" + pattern
    if not hasattr(env, key):
        setattr(env, key, [i for i, n in enumerate(s.body_names) if __import__("re").fullmatch(pattern, n)])
    f = torch.norm(_t(s.data.net_forces_w)[:, getattr(env, key)], dim=-1)
    return f


def rew_feet_support(env):
    """Weight on both soles, nothing on knees / pelvis / hands, torso up: the squat -> stand route."""
    feet = (_contact(env, "contact_forces", ".*_ankle_roll_link") > 10.0).all(dim=1)
    other = (_contact(env, "contact_forces", r"(.*_knee_link|pelvis|.*_hip_.*_link|.*_wrist_.*_link|.*_hand_.*|.*_elbow_link)") > 10.0).any(dim=1)
    return (feet & ~other).float() * (torso_up(env) > 0.6).float() * torch.clamp(pelvis_z(env) / P.TARGET_PELVIS_Z, 0, 1)


def pen_knee_ground_upright(env):
    """Knees on the floor while the torso is upright (= kneeling)."""
    knee = (_contact(env, "contact_forces", ".*_knee_link") > 10.0).any(dim=1)
    return knee.float() * (torso_up(env) > 0.8).float()


def violent(env, ang_vel_max: float = 5.0, force_max: float = 1500.0):
    """Terminate on motions a real G1 must not make: pelvis spinning faster than ang_vel_max (kip-ups, flips) or any
    body (feet included) taking more than force_max (impacts, landings from a jump)."""
    w = torch.norm(_t(_robot(env).data.root_ang_vel_w), dim=-1)
    s = env.scene.sensors["contact_forces"]
    f = torch.norm(_t(s.data.net_forces_w), dim=-1).max(dim=1).values
    return ((w > ang_vel_max) | (f > force_max)) & (env.episode_length_buf > 15)


def pen_joint_overspeed(env, limit: float = 6.0):
    return torch.sum(torch.square(torch.clamp(_jvel(env).abs() - limit, min=0.0)), dim=1)


def pen_base_speed(env, lin_limit: float = 0.5, ang_limit: float = 1.5):
    """Quasi-static get-up: squared excess of pelvis linear speed over lin_limit (m/s) and angular speed over
    ang_limit (rad/s). Ballistic (jumping) get-ups do not transfer between simulators."""
    r = _robot(env)
    v = torch.norm(_t(r.data.root_lin_vel_w), dim=1)
    w = torch.norm(_t(r.data.root_ang_vel_w), dim=1)
    return torch.square(torch.clamp(v - lin_limit, min=0.0)) + torch.square(torch.clamp(w - ang_limit, min=0.0))


def pen_pose_up(env):
    """Dense (L1) distance of all 29 joints to SONIC's default pose while standing. The exp-shaped rew_stand_pose
    gives no gradient far from the default (r7 stood with a hip yaw twisted 2.4 rad)."""
    return torch.sum(torch.abs(obs_joint_pos(env)), dim=1) * standing_mask(env, 0.55, 0.7)


def rew_pose_wide(env, scale: float = 4.0):
    """Positive, wide pose reward while standing: exp(-sum|q - q0| / scale). Has gradient far from the default
    (unlike rew_stand_pose) and never makes standing worse than lying (unlike pen_pose_up, which made r9 stay down)."""
    return torch.exp(-torch.sum(torch.abs(obs_joint_pos(env)), dim=1) / scale) * standing_mask(env, 0.55, 0.7)


def rew_pelvis_level(env, std_deg: float = 5.0):
    """Positive: pelvis tilt near 0 while standing (hand-over gate: tilt <= 3 deg). r7 stood with 21-25 deg."""
    g = _t(_robot(env).data.projected_gravity_b)
    tilt = torch.rad2deg(torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0)))
    return torch.exp(-torch.square(tilt / std_deg)) * standing_mask(env, 0.55, 0.7)


def rew_legs_default(env, scale: float = 0.5):
    """Positive, sharp: 12 leg joints near SONIC default while standing (gate: legs within 0.15 rad)."""
    return torch.exp(-torch.sum(torch.abs(obs_joint_pos(env)[:, :12]), dim=1) / scale) * standing_mask(env, 0.55, 0.7)
