"""PAL Kangaroo WBC configurations, trained with SuperMimic.

Robot-specific choices only (the WBC task's: bodies, action scales, randomization);
everything else lives in ``wbc_env_cfg.py``. Kangaroo facts that shape the mapping:
  - a leg is a hip-ankle slide (``leg_*_length_joint``) with a passive knee linkage closed
    on it (``leg_*_femur_joint``, ``leg_*_knee_joint``). The state holds the actuated
    joints; the linkage follows from the leg length (``kangaroo_passive_leg_joints``);
  - the IMU sits on the torso (``pelvis_2_link``), after the two waist joints.
"""

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from pal_mjlab.rl.supermimic.names import SuperMimicEnvCfg
from pal_mjlab.robots import (
  ANKLE_XY_CONVEX_HULL_POINTS,
  HIP_XY_CONVEX_HULL_POINTS,
  KANGAROO_ACTION_SCALE,
  KANGAROO_ACTUATOR_NAMES,
  KANGAROO_GRIPPERS_ACTION_SCALE,
  KANGAROO_GRIPPERS_ACTUATOR_NAMES,
  KANGAROO_HANDS_ACTION_SCALE,
  KANGAROO_HANDS_ACTUATOR_NAMES,
  REGEX_ALL_ACTUATED_JOINTS,
  get_kangaroo_grippers_robot_cfg,
  get_kangaroo_hands_robot_cfg,
  get_kangaroo_robot_cfg,
  kangaroo_passive_leg_joints,
)
from pal_mjlab.tasks.supermimic_wbc import mdp
from pal_mjlab.tasks.supermimic_wbc.wbc_env_cfg import make_wbc_env_cfg
from pal_mjlab.tasks.velocity.mdp import joint_torques_magnitude, raw_action_metrics

ANCHOR_BODY = "base_link"
TORSO_BODY = "pelvis_2_link"
IMU_SITE = "imu"
FEET_BODIES = ("leg_left_5_link", "leg_right_5_link")


# The WBC task's tracked bodies of the base Kangaroo (4-DoF arms); the first one is the anchor.
BODY_NAMES = (
  ANCHOR_BODY,
  TORSO_BODY,
  "leg_left_3_link",
  "leg_left_4_link",
  "leg_left_5_link",
  "leg_right_3_link",
  "leg_right_4_link",
  "leg_right_5_link",
  "arm_left_2_link",
  "arm_left_3_link",
  "arm_left_tip_link",
  "arm_right_2_link",
  "arm_right_3_link",
  "arm_right_tip_link",
)
# With grippers (7-DoF arms): the link after the elbow is arm_*_4_link.
GRIPPERS_BODY_NAMES = (
  ANCHOR_BODY,
  TORSO_BODY,
  "leg_left_3_link",
  "leg_left_4_link",
  "leg_left_5_link",
  "leg_right_3_link",
  "leg_right_4_link",
  "leg_right_5_link",
  "arm_left_2_link",
  "arm_left_4_link",
  "arm_left_tip_link",
  "arm_right_2_link",
  "arm_right_4_link",
  "arm_right_tip_link",
)
# With hands (5-DoF arms, as the grippers' up to the elbow): the link after the elbow is
# arm_*_4_link; arm_*_tip_link is the unrotated wrist frame, as on the grippers.
HANDS_BODY_NAMES = GRIPPERS_BODY_NAMES


# The bodies of the collision capsules that can touch each other (``self_collisions``),
# besides the ones the grippers add (``arm_*_7_link``).
SELF_COLLISION_BODIES = (
  "pelvis_2_link",
  "arm_left_4_link",
  "arm_right_4_link",
  *(
    f"leg_{side}_{link}_link"
    for side in ("left", "right")
    for link in ("1", "foot", "ankle", "foot_collision_avoidance_capsule", "femur", "knee")
  ),
)
GRIPPERS_SELF_COLLISION_BODIES = (*SELF_COLLISION_BODIES, "arm_left_7_link", "arm_right_7_link")
# The hands': the forearm capsule (arm_*_5_link) and the thumb's (hand_*_palm_link). The
# palm is a box, which the geometric self-collision term leaves out.
HANDS_SELF_COLLISION_BODIES = (
  *SELF_COLLISION_BODIES,
  "arm_left_5_link",
  "arm_right_5_link",
  "hand_left_palm_link",
  "hand_right_palm_link",
)

# The bodies whose height error ends an episode: the feet and the hands. (WBC checks the
# last arm link; its tip is rigidly attached to it, and among the tracked bodies.)
EE_TERMINATION_BODIES = (*FEET_BODIES, "arm_left_tip_link", "arm_right_tip_link")

FOOT_GEOMS = tuple(
  f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(0, 12, 2)
)
BODY_GEOMS = (
  "leg_left_femur_collision",
  "leg_right_femur_collision",
  "leg_left_knee_collision",
  "leg_left_knee_bar_collision",
  "leg_right_knee_collision",
  "leg_right_knee_bar_collision",
  "arm_left_4_collision",  # arm 3 has no collision geom
  "arm_right_4_collision",
  "pelvis_2_collision",
)

JOINT_FRICTION = {
  r"leg_.*_1_joint": (-0.1, 0.1),
  r"leg_.*_2_joint": (-0.25, 0.25),
  r"leg_.*_3_joint": (-0.2, 0.2),
  r"leg_.*_4_joint": (-0.15, 0.15),
  r"leg_.*_5_joint": (-0.1, 0.1),
  r"^(?!(?:leg_.*_1_joint|leg_.*_2_joint|leg_.*_3_joint|leg_.*_4_joint|leg_.*_5_joint)$).*": (
    -0.008,
    0.008,
  ),
}
JOINT_DAMPING = {
  r"leg_.*_1_joint": (-0.2, 0.2),
  r"leg_.*_2_joint": (-0.2, 0.2),
  r"leg_.*_3_joint": (-0.1, 0.1),
  r"leg_.*_4_joint": (-0.1, 0.1),
  r"leg_.*_5_joint": (-0.1, 0.1),
}
JOINT_ARMATURE = {
  r"leg_.*_1_joint": (-0.1, 0.1),
  r"leg_.*_2_joint": (-0.25, 0.25),
  r"leg_.*_3_joint": (-0.075, 0.075),
  r"leg_.*_4_joint": (-0.05, 0.05),
  r"leg_.*_5_joint": (-0.005, 0.005),
}


# Joint tracking stds (rad, rad/s; m, m/s for the leg length joints): about the error the
# policy must still correct, where each joint's kernel is steepest (std / sqrt 2). Tighter
# on the legs and pelvis, which hold the robot up; the leg length joint's 3 cm is ~5% of
# its range, as 0.15 rad of a hip's.
JOINT_POS_STD = {
  r"leg_.*_length_joint": 0.03,
  r"leg_.*_[1-5]_joint|pelvis_.*": 0.15,
  r"arm_.*|gripper_.*|hand_.*": 0.25,  # hand_*: the hands' wrist, as the other wrists
}
JOINT_VEL_STD = {
  r"leg_.*_length_joint": 0.2,
  r"leg_.*_[1-5]_joint|pelvis_.*": 1.0,
  r"arm_.*|gripper_.*|hand_.*": 1.5,
}

def _joint_dr(func, ranges: dict) -> EventTermCfg:
  return EventTermCfg(
    mode="startup",
    func=func,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "add",
      "ranges": ranges,
      "shared_random": False,
    },
  )


def _convex_hull(suffix: str, joints: tuple[str, str], hull_points) -> RewardTermCfg:
  """The joint pair of each leg inside its convex hull (the hull points follow the pair's
  order: ``leg_*_2_joint`` hip pitch, ``leg_*_3_joint`` hip roll; likewise the ankle)."""
  return RewardTermCfg(
    func=mdp.joint_limits_convex_hull,
    weight=-10.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
      "metrics_suffix": suffix,
      "joint_names_group": [
        [f"leg_{side}_{j}_joint" for j in joints] for side in ("left", "right")
      ],
      "margin": 0.02,
      "hull_points": hull_points,
    },
  )


def _arm_metrics(joints: range) -> dict[str, MetricsTermCfg]:
  metrics = {
    f"arm_{i}_joint_torque_mag": MetricsTermCfg(
      func=joint_torques_magnitude,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(f"arm_left_{i}_joint",))},
    )
    for i in joints
  }
  metrics.update(raw_action_metrics([f"arm_left_{i}_joint" for i in joints]))
  return metrics


def _imagination_bodies(body_names, self_collision_bodies) -> tuple[str, ...]:
  """FK bodies of the imagination: the command's (tracking, failures), then the
  self-collision capsules'."""
  return (*body_names, *(n for n in self_collision_bodies if n not in body_names))


def _motion_cmd(cfg: SuperMimicEnvCfg) -> mdp.WbcMotionCommandCfg:
  assert cfg.commands is not None
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, mdp.WbcMotionCommandCfg)
  return motion_cmd


def pal_kangaroo_flat_supermimic_wbc_env_cfg(play: bool = False) -> SuperMimicEnvCfg:
  """PAL Kangaroo (4-DoF arms) flat-ground WBC, trained with SuperMimic."""
  cfg = make_wbc_env_cfg()

  cfg.scene.entities = {"robot": get_kangaroo_robot_cfg()}
  cfg.sim.mujoco.timestep = 0.002
  cfg.decimation = 10
  cfg.viewer.body_name = ANCHOR_BODY

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_ACTUATOR_NAMES

  motion_cmd = _motion_cmd(cfg)
  motion_cmd.anchor_body_name = ANCHOR_BODY
  motion_cmd.body_names = BODY_NAMES
  motion_cmd.cop_body_names = FEET_BODIES
  motion_cmd.joint_position_range = (-0.05, 0.05)
  motion_cmd.tracked_body_names = ("arm_right_tip_link", "arm_left_tip_link")
  motion_cmd.robot_type = "Kangaroo"

  # The actuated joints: the state's, the measured ones.
  actuated = SceneEntityCfg("robot", joint_names=(REGEX_ALL_ACTUATED_JOINTS,))
  proprio = cfg.observations["proprio"].terms
  proprio["base_ang_vel"].params["site"] = IMU_SITE
  proprio["imu_projected_gravity"].params["site"] = IMU_SITE
  proprio["joint_pos"].params["asset_cfg"] = actuated
  proprio["joint_vel"].params["asset_cfg"] = actuated
  for name in ("joint_limit", "motion_joint_pos", "motion_joint_pos_l2", "motion_joint_vel"):
    cfg.rewards[name].params["asset_cfg"] = actuated
  for name in ("motion_joint_pos", "motion_joint_pos_l2"):
    cfg.rewards[name].params["std"] = dict(JOINT_POS_STD)
  cfg.rewards["motion_joint_vel"].params["std"] = dict(JOINT_VEL_STD)
  cfg.rewards["convex_hull_joint_limits_hip"] = _convex_hull(
    "hipXY", ("2", "3"), HIP_XY_CONVEX_HULL_POINTS
  )
  cfg.rewards["convex_hull_joint_limits_ankle"] = _convex_hull(
    "ankleXY", ("4", "5"), ANKLE_XY_CONVEX_HULL_POINTS
  )
  cfg.terminations["ee_body_pos"].params["body_names"] = EE_TERMINATION_BODIES

  # Domain randomization, and ξ: what the world model and critic see of it.
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (TORSO_BODY,)
  cfg.events["encoder_bias"].params["asset_cfg"] = actuated
  cfg.events["body_friction"] = EventTermCfg(
    mode="startup",
    func=mdp.dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=BODY_GEOMS),
      "operation": "abs",
      "ranges": (0.3, 2.0),
      "shared_random": False,
    },
  )
  cfg.events["joint_friction"] = _joint_dr(mdp.dr.dof_frictionloss, JOINT_FRICTION)
  cfg.events["joint_damping"] = _joint_dr(mdp.dr.dof_damping, JOINT_DAMPING)
  cfg.events["joint_armature"] = _joint_dr(mdp.dr.dof_armature, JOINT_ARMATURE)

  imagination = cfg.imagination
  imagination.bodies = _imagination_bodies(BODY_NAMES, SELF_COLLISION_BODIES)
  imagination.sites = (IMU_SITE,)
  imagination.passive_joints = kangaroo_passive_leg_joints
  assert imagination.context is not None
  context = imagination.context.params
  context["friction_asset_cfg"] = SceneEntityCfg("robot", geom_names=FOOT_GEOMS)
  context["bias_asset_cfg"] = actuated
  context["com_asset_cfg"] = SceneEntityCfg("robot", body_names=(TORSO_BODY,))
  context["body_friction_asset_cfg"] = SceneEntityCfg("robot", geom_names=BODY_GEOMS)

  cfg.metrics = _arm_metrics(range(1, 5))

  # Play: the WBC task's play settings.
  if play:
    cfg.auto_reset = True
    cfg.episode_length_s = int(1e9)
    cfg.observations["proprio"].enable_corruption = False
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    cfg.curriculum.pop("reset_noise", None)
    motion_cmd.sampling_mode = "start"
    motion_cmd.rel_fixed_command = 0.0

  return cfg


def pal_kangaroo_grippers_flat_supermimic_wbc_env_cfg(
  play: bool = False,
) -> SuperMimicEnvCfg:
  """PAL Kangaroo with grippers (7-DoF arms) flat-ground WBC, trained with SuperMimic: the
  base Kangaroo's, with the grippers robot, its 7-DoF arms and their extra capsules."""
  cfg = pal_kangaroo_flat_supermimic_wbc_env_cfg(play=play)

  cfg.scene.entities = {"robot": get_kangaroo_grippers_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_GRIPPERS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_GRIPPERS_ACTUATOR_NAMES

  motion_cmd = _motion_cmd(cfg)
  motion_cmd.body_names = GRIPPERS_BODY_NAMES
  motion_cmd.robot_type = "Kangaroo_grippers"

  cfg.imagination.bodies = _imagination_bodies(
    GRIPPERS_BODY_NAMES, GRIPPERS_SELF_COLLISION_BODIES
  )
  cfg.metrics = _arm_metrics(range(1, 8))

  return cfg


def pal_kangaroo_hands_flat_supermimic_wbc_env_cfg(
  play: bool = False,
) -> SuperMimicEnvCfg:
  """PAL Kangaroo with Seed Robotics hands (5-DoF arms, 2-DoF wrist) flat-ground WBC, trained
  with SuperMimic: the base Kangaroo's, with the hands robot, its arms and wrists, and its
  forearm and thumb capsules."""
  cfg = pal_kangaroo_flat_supermimic_wbc_env_cfg(play=play)

  cfg.scene.entities = {"robot": get_kangaroo_hands_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_HANDS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_HANDS_ACTUATOR_NAMES

  motion_cmd = _motion_cmd(cfg)
  motion_cmd.body_names = HANDS_BODY_NAMES
  motion_cmd.robot_type = "Kangaroo_hands"

  cfg.imagination.bodies = _imagination_bodies(HANDS_BODY_NAMES, HANDS_SELF_COLLISION_BODIES)
  cfg.metrics = _arm_metrics(range(1, 6))

  return cfg
