"""PAL Robotics Kangaroo Flat terrain tracking configuration."""

import math
import re
from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from pal_mjlab.robots import (
  ANKLE_XY_CONVEX_HULL_POINTS,
  HIP_XY_CONVEX_HULL_POINTS,
  KANGAROO_ACTION_SCALE,
  KANGAROO_ACTUATOR_NAMES,
  KANGAROO_GRIPPERS_ACTION_SCALE,
  KANGAROO_GRIPPERS_ACTUATOR_NAMES,
  KANGAROO_HANDS_ACTION_SCALE,
  KANGAROO_HANDS_ACTUATOR_NAMES,
  get_kangaroo_grippers_robot_cfg,
  get_kangaroo_hands_robot_cfg,
  get_kangaroo_robot_cfg,
)
from pal_mjlab.robots.pal_kangaroo.kangaroo_constants import NATURAL_FREQ
from pal_mjlab.tasks.tracking.mdp import RampedJointPositionActionCfg
from pal_mjlab.tasks.velocity import mdp

# The grippers tracking gives the arms and the waist the action scale of softer
# gains than their own: those of this natural frequency [Hz].
ARM_WAIST_ACTION_SCALE_FREQ_HZ = 1.5


def pal_kangaroo_flat_tracking_env_cfg(
  has_state_estimation: bool = False,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics Talos flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_kangaroo_robot_cfg()}
  cfg.sim.mujoco.timestep = 0.002
  cfg.decimation = 10

  geom_names = tuple(
    f"{side}_foot{i}_collision"
    for side in ("left", "right")
    for i in [0, 2, 4, 6, 8, 10]
  )

  body_geoms = (
    # # Femur
    "leg_left_femur_collision",
    "leg_right_femur_collision",
    # Knee
    "leg_left_knee_collision",
    "leg_left_knee_bar_collision",
    "leg_right_knee_collision",
    "leg_right_knee_bar_collision",
    # Arms (4 only — arm 3 has no collision geom)
    "arm_left_4_collision",
    "arm_right_4_collision",
    # Pelvis
    "pelvis_2_collision",
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_ACTUATOR_NAMES

  assert cfg.commands is not None
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "base_link"
  motion_cmd.body_names = (
    "base_link",
    "pelvis_2_link",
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
  # The joint position range was changed from +/- 0.1 to +/- 0.05 since the passive joints
  # were also being affected, sometimes causing the knee bar to penetrate the foot.
  motion_cmd.joint_position_range = (-0.05, 0.05)

  ## Observations
  cfg.observations["actor"].terms["imu_projected_gravity"] = ObservationTermCfg(
    func=mdp.imu_projected_gravity,
    params={"sensor_name": "robot/imu_quat"},
    noise=Unoise(n_min=-0.02, n_max=0.02),
  )
  cfg.observations["critic"].terms["imu_projected_gravity"] = ObservationTermCfg(
    func=mdp.imu_projected_gravity,
    params={"sensor_name": "robot/imu_quat"},
  )
  cfg.observations["critic"].terms["base_lin_acc"] = ObservationTermCfg(
    func=mdp.builtin_sensor,
    params={"sensor_name": "robot/imu_lin_acc"},
  )

  # The hull points should correspond to the respective joints defined in the joint_names_group order
  # leg_*_2_joint corresponds to Hip Pitch and leg_*_3_joint corresponds to Hip roll
  cfg.rewards["convex_hull_joint_limits_hip"] = RewardTermCfg(
    func=mdp.joint_limits_convex_hull,
    weight=-10.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
      "metrics_suffix": "hipXY",
      "joint_names_group": [
        [r"leg_left_2_joint", r"leg_left_3_joint"],
        [r"leg_right_2_joint", r"leg_right_3_joint"],
      ],
      "margin": 0.02,
      "hull_points": HIP_XY_CONVEX_HULL_POINTS,
    },
  )

  cfg.rewards["convex_hull_joint_limits_ankle"] = RewardTermCfg(
    func=mdp.joint_limits_convex_hull,
    weight=-10.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
      "margin": 0.02,
      "metrics_suffix": "ankleXY",
      "joint_names_group": [
        [r"leg_left_4_joint", r"leg_left_5_joint"],
        [r"leg_right_4_joint", r"leg_right_5_joint"],
      ],
      "hull_points": ANKLE_XY_CONVEX_HULL_POINTS,
    },
  )

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["body_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=body_geoms),  # Set per-robot.
      "operation": "abs",
      "ranges": (0.3, 2.0),
      "shared_random": False,  # All body geoms share the same friction.
    },
  )

  cfg.events["base_com"].params["asset_cfg"].body_names = ("pelvis_2_link",)

  # The joint velocities are read with less noise than mjlab's 0.5.
  cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.05, n_max=0.05)

  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "leg_left_5_link",
    "leg_right_5_link",
    "arm_left_5_link",
    "arm_right_5_link",
  )

  cfg.viewer.body_name = "base_link"

  # Modify observations if we don't have state estimation.
  if not has_state_estimation:
    new_actor_terms = {
      k: v
      for k, v in cfg.observations["actor"].terms.items()
      # I added motion_anchor_ori_b but might not be necessary,
      # and i wonder if i should add lin acc when state
      # estimation is false
      if k not in ["motion_anchor_pos_b", "motion_anchor_ori_b", "base_lin_vel"]
    }
    cfg.observations["actor"] = ObservationGroupCfg(
      terms=new_actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    # Disable RSI randomization.
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}

    motion_cmd.sampling_mode = "start"

  return cfg


def pal_kangaroo_hands_flat_env_cfg(
  has_state_estimation: bool = False,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with hands (5 DoF per arms) rough terrain velocity configuration."""
  cfg = pal_kangaroo_flat_tracking_env_cfg(
    has_state_estimation=has_state_estimation, play=play
  )

  cfg.scene.entities = {"robot": get_kangaroo_hands_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_HANDS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_HANDS_ACTUATOR_NAMES

  return cfg


def pal_kangaroo_grippers_flat_tracking_env_cfg(
  has_state_estimation: bool = False,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with grippers (7 DoF per arm) flat terrain tracking configuration.

  It tracks every link that an actuated joint moves, so that the pose of its own
  link pins each joint. With the bodies tracked on the 4-DoF arms alone, the wrist
  (three joints up to the hand) has two joint solutions for one pose of the hand.
  """
  cfg = pal_kangaroo_flat_tracking_env_cfg(
    has_state_estimation=has_state_estimation, play=play
  )

  cfg.scene.entities = {"robot": get_kangaroo_grippers_robot_cfg()}
  # mjlab's tracking default: the same 50 Hz policy as the 2 ms x 10 of the
  # other Kangaroo tracking tasks, with 2.5x fewer physics steps.
  cfg.sim.mujoco.timestep = 0.005
  cfg.decimation = 4
  # The knee linkage and the self collisions take more constraint rows than
  # mjlab's default of 250 per world (up to 329 seen with real motions).
  cfg.sim.njmax = 1024

  # Its targets can ramp as pal_policy_controller's do (target_ramp, off by default).
  base_action = cfg.actions["joint_pos"]
  assert isinstance(base_action, JointPositionActionCfg)
  joint_pos_action = RampedJointPositionActionCfg(
    **{f.name: getattr(base_action, f.name) for f in fields(base_action) if f.init}
  )
  # A unit action moves the targets of the arms and the waist as far as it would
  # with gains at ARM_WAIST_ACTION_SCALE_FREQ_HZ.
  softer = (NATURAL_FREQ / (2.0 * math.pi * ARM_WAIST_ACTION_SCALE_FREQ_HZ)) ** 2
  joint_pos_action.scale = {
    name: scale * softer if name.startswith(("arm_", "pelvis_")) else scale
    for name, scale in KANGAROO_GRIPPERS_ACTION_SCALE.items()
  }
  joint_pos_action.actuator_names = KANGAROO_GRIPPERS_ACTUATOR_NAMES
  cfg.actions["joint_pos"] = joint_pos_action

  assert cfg.commands is not None
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  # The base, then every link that an actuated joint moves, in the model's order.
  motion_cmd.body_names = (
    "base_link",
    "pelvis_1_link",
    "pelvis_2_link",
    *(f"arm_{side}_{i}_link" for side in ("left", "right") for i in range(1, 8)),
    *(
      f"leg_{side}_{i}_link"
      for side in ("left", "right")
      for i in ("1", "2", "3", "length", "4", "5")
    ),
  )

  # The hands are the last links of the 7-DoF arms.
  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "leg_left_5_link",
    "leg_right_5_link",
    "arm_left_7_link",
    "arm_right_7_link",
  )

  return cfg


def pal_kangaroo_hands_flat_tracking_env_cfg(
  has_state_estimation: bool = False,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with hands (5 DoF per arm) flat terrain tracking configuration.

  It is the grippers' tracking on the 5-DoF arms: the hands, whose joints the
  model leaves out, are fixed to the fifth links.
  """
  cfg = pal_kangaroo_grippers_flat_tracking_env_cfg(
    has_state_estimation=has_state_estimation, play=play
  )

  cfg.scene.entities = {"robot": get_kangaroo_hands_robot_cfg()}

  # The grippers' action without the two wrist joints the hands model lacks.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  assert isinstance(joint_pos_action.scale, dict)
  joint_pos_action.scale = {
    name: joint_pos_action.scale[name] for name in KANGAROO_HANDS_ACTION_SCALE
  }
  joint_pos_action.actuator_names = KANGAROO_HANDS_ACTUATOR_NAMES

  assert cfg.commands is not None
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.body_names = tuple(
    name
    for name in motion_cmd.body_names
    if not re.fullmatch(r"arm_.*_[67]_link", name)
  )

  # The hands are fixed to the last links of the 5-DoF arms.
  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "leg_left_5_link",
    "leg_right_5_link",
    "arm_left_5_link",
    "arm_right_5_link",
  )

  return cfg
