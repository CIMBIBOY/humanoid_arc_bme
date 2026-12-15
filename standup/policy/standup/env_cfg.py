"""G1 29-DoF (+ Dex3 hands held passive) get-up env: start lying, end standing still in SONIC's default pose.

Realistic actuators (SONIC kp/kd, URDF effort limits, torque-speed DC-motor curve, deploy armature), self-collisions
ON, 50 Hz policy, 200 Hz physics. HoST-style upward assist force on the torso that the curriculum fades to zero.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
import isaaclab.envs.mdp as base_mdp
from isaaclab_physx.physics import PhysxCfg

from . import mdp
from . import robot_params as P

# STANDUP_STAGE=1: r5-style mild motion penalties (discovery); default 2: quasi-static penalties (r7 on)
_STAGE1 = os.environ.get("STANDUP_STAGE", "2") == "1"
G1_USD = os.environ.get("STANDUP_G1_USD", (__import__("os").environ["ARC_DATA_DIR"] + "/assets_60/G1_29dof/g1.usd"))


def _group(names, motor_sat, vel):
    idx = [P.JOINTS.index(n) for n in names]
    return DCMotorCfg(
        joint_names_expr=list(names),
        actuator_effort_limit={P.JOINTS[i]: float(P.EFFORT[i]) for i in idx},
        actuator_velocity_limit=vel,
        saturation_effort=motor_sat,
        stiffness={P.JOINTS[i]: P.KP[i] for i in idx},
        damping={P.JOINTS[i]: P.KD[i] for i in idx},
        armature={P.JOINTS[i]: P.ARMATURE[i] for i in idx},
        friction=0.0,
    )


_J = P.JOINTS
_M7520_22 = [j for j in _J if any(k in j for k in ("hip_pitch", "hip_roll", "knee"))]
_M7520_14 = [j for j in _J if "hip_yaw" in j or j == "waist_yaw_joint"]
_M5020x2 = [j for j in _J if "ankle" in j or j in ("waist_roll_joint", "waist_pitch_joint")]
_M5020 = [j for j in _J if any(k in j for k in ("shoulder", "elbow", "wrist_roll"))]
_M4010 = [j for j in _J if "wrist_pitch" in j or "wrist_yaw" in j]
assert len(_M7520_22 + _M7520_14 + _M5020x2 + _M5020 + _M4010) == 29

G1_STANDUP_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=G1_USD,
        # "PhysX" = full collision set (44 links). The default "SimplifiedPhysX" has NO collision on thighs, upper arms,
        # elbows, forearms, waist and ankle-pitch links (found 03:30; r1/r2 were trained with it and pushed limbs
        # through the floor).
        variants={"Physics": os.environ.get("STANDUP_PHYSICS_VARIANT", "PhysX")},
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=100.0, max_angular_velocity=100.0, max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={**{j: d for j, d in zip(P.JOINTS, P.DEFAULT_ANGLES)}, ".*_hand_.*": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "m7520_22": _group(_M7520_22, 180.0, 20.0),
        "m7520_14": _group(_M7520_14, 120.0, 32.0),
        "m5020x2": _group(_M5020x2, 70.0, 37.0),
        "m5020": _group(_M5020, 35.0, 37.0),
        "m4010": _group(_M4010, 7.0, 22.0),
        # Dex3 fingers: not controlled by the policy, soft PD to zero (open), finger motors are weak
        "hands": ImplicitActuatorCfg(joint_names_expr=[".*_hand_.*"], stiffness=2.0, damping=0.1,
                                     actuator_effort_limit=1.0),
    },
)


@configclass
class StandupSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0),
    )
    robot: ArticulationCfg = G1_STANDUP_CFG
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=False)
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))


JOINTS_HW = SceneEntityCfg("robot", joint_names=P.JOINTS, preserve_order=True)


@configclass
class ActionsCfg:
    joints = mdp.SmoothJointPositionActionCfg(
        asset_name="robot", joint_names=P.JOINTS, preserve_order=True, scale=P.ACTION_SCALE, use_default_offset=True,
        delay_prob=float(os.environ.get("STANDUP_DELAY_PROB", "0.5")))


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        ang_vel = ObsTerm(func=base_mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2))
        gravity = ObsTerm(func=base_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=mdp.obs_joint_pos, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.obs_joint_vel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.obs_last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = P.HISTORY
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(PolicyCfg):
        privileged = ObsTerm(func=mdp.obs_privileged)

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


BODY_NOT_FEET = SceneEntityCfg("contact_forces", body_names=["pelvis", "torso_link", ".*_hip_.*_link", ".*_knee_link",
                                                             ".*_shoulder_.*_link", ".*_elbow_link", ".*_wrist_.*_link",
                                                             "waist_.*_link"])
FEET = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "static_friction_range": (0.3, 1.5),
                "dynamic_friction_range": (0.25, 1.3), "restitution_range": (0.0, 0.1), "num_buckets": 64},
    )
    torso_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link", "pelvis"]),
                "mass_distribution_params": (-1.0, 3.0), "operation": "add"},
    )
    hand_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*_wrist_yaw_link", ".*_hand_palm_link"]),
                "mass_distribution_params": (0.8, 1.3), "operation": "scale"},
    )
    gains = EventTerm(
        func=base_mdp.randomize_actuator_gains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=P.JOINTS), "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2), "operation": "scale"},
    )
    torso_com = EventTerm(
        func=base_mdp.randomize_rigid_body_com, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"]),
                "com_range": {"x": (-0.03, 0.03), "y": (-0.02, 0.02), "z": (-0.03, 0.03)}},
    )
    armature = EventTerm(
        func=base_mdp.randomize_joint_parameters, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=P.JOINTS), "armature_distribution_params": (0.8, 1.5),
                "operation": "scale", "distribution": "uniform"},
    )
    push = EventTerm(
        func=base_mdp.push_by_setting_velocity, mode="interval", interval_range_s=(2.0, 4.0),
        params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4), "yaw": (-0.4, 0.4)}},
    )
    reset_lying = EventTerm(func=mdp.reset_lying, mode="reset",
                            params={"prone_prob": 0.0, "joint_noise": 0.15, "z": 0.10})


@configclass
class RewardsCfg:
    height = RewTerm(func=mdp.rew_height_sq, weight=2.5)
    feet_support = RewTerm(func=mdp.rew_feet_support, weight=1.5)
    upright = RewTerm(func=mdp.rew_upright, weight=1.0)
    height_fine = RewTerm(func=mdp.rew_height_fine, weight=1.5)
    stand_pose = RewTerm(func=mdp.rew_stand_pose, weight=3.0, params={"std": 0.3})
    still = RewTerm(func=mdp.rew_still, weight=1.5)
    pose_wide = RewTerm(func=mdp.rew_pose_wide, weight=3.0)
    pelvis_level = RewTerm(func=mdp.rew_pelvis_level, weight=2.0)
    legs_default = RewTerm(func=mdp.rew_legs_default, weight=2.0)
    feet_contact = RewTerm(func=mdp.rew_feet_contact, weight=0.5, params={"sensor_cfg": FEET})
    torque = RewTerm(func=mdp.pen_torque_norm, weight=-0.05)
    torque_sat = RewTerm(func=mdp.pen_torque_saturation, weight=-0.3 if _STAGE1 else -1.0)
    overspeed = RewTerm(func=mdp.pen_joint_overspeed, weight=-0.05 if _STAGE1 else -0.2, params={"limit": 6.0 if _STAGE1 else 4.0})
    base_speed = RewTerm(func=mdp.pen_base_speed, weight=0.0 if _STAGE1 else -2.0)
    joint_vel = RewTerm(func=mdp.pen_joint_vel, weight=-2.0e-3)
    joint_acc = RewTerm(func=mdp.pen_joint_acc, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.pen_action_rate, weight=-0.02)
    joint_limits = RewTerm(func=mdp.pen_joint_limits, weight=-2.0)
    impact = RewTerm(func=mdp.pen_impact, weight=-0.3, params={"sensor_cfg": BODY_NOT_FEET, "threshold": 300.0})
    ang_vel = RewTerm(func=mdp.pen_ang_vel, weight=-0.05)
    bad = RewTerm(func=base_mdp.is_terminated, weight=-100.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    bad_state = DoneTerm(func=mdp.bad_state)
    violent = DoneTerm(func=mdp.violent)


@configclass
class CurriculumCfg:
    assist = CurrTerm(func=mdp.assist_curriculum)


@configclass
class G1StandupEnvCfg(ManagerBasedRLEnvCfg):
    scene: StandupSceneCfg = StandupSceneCfg(num_envs=4096, env_spacing=3.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    commands = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = float(os.environ.get("STANDUP_EPISODE_S", "16.0"))
        self.sim.dt = P.SIM_DT
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=2**20, gpu_max_rigid_contact_count=2**24,
                                    gpu_found_lost_pairs_capacity=2**23, gpu_total_aggregate_pairs_capacity=2**23,
                                    gpu_found_lost_aggregate_pairs_capacity=2**26)
        self.scene.contact_forces.update_period = self.sim.dt
        self.viewer.eye = (3.0, 3.0, 1.8)
        self.viewer.lookat = (0.0, 0.0, 0.4)
