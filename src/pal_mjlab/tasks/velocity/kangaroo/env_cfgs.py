"""PAL Robotics KANGAROO velocity tracking environment configurations."""

import math
from dataclasses import fields, replace

import mjlab.terrains as terrain_gen
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, MetricsTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg

from pal_mjlab.actuators import BacklashPdActuatorCfg, SpeedLimitedPdActuatorCfg
from pal_mjlab.robots import (
  ANKLE_XY_CONVEX_HULL_POINTS,
  HIP_XY_CONVEX_HULL_POINTS,
  KANGAROO_ACTION_SCALE,
  KANGAROO_ACTUATOR_NAMES,
  KANGAROO_GRIPPERS_ACTION_SCALE,
  KANGAROO_GRIPPERS_ACTUATOR_NAMES,
  KANGAROO_HANDS_ACTION_SCALE,
  KANGAROO_HANDS_ACTUATOR_NAMES,
  KANGAROO_HIP_ROLL_PARAMS,
  KANGAROO_LOWER_BODY_ACTION_SCALE,
  KANGAROO_LOWER_BODY_ACTUATOR_NAMES,
  REGEX_ALL_ACTUATED_JOINTS,
  REGEX_FEMUR_AND_KNEE_LINKS,
  REGEX_HIP_ROLL_JOINTS,
  REGEX_LEG_LENGTH_JOINTS_ONLY,
  get_kangaroo_grippers_robot_cfg,
  get_kangaroo_hands_robot_cfg,
  get_kangaroo_lower_body_robot_cfg,
  get_kangaroo_robot_cfg,
)
from pal_mjlab.tasks.velocity import mdp
from pal_mjlab.tasks.velocity.mdp.arm_poses import ArmPoseLibraryCfg
from pal_mjlab.terrains import BoxStraightStairsTerrainCfg, HfConstantRampTerrainCfg

# Hip roll backlash measured on the real robot: ~2 cm of free lateral foot motion
# with the leg in the air in position control. With the ~0.74-0.80 m hip-roll-to-sole
# lever arm that is ~0.025-0.027 rad of total play; the range goes up to ~3 cm at the
# foot for robustness (and down to 0 so a tighter joint is also covered).
HIP_ROLL_BACKLASH_RANGE = (0.0, 0.04)
# Real transmission speed limits of the legs: worst case ("min") over the joint
# workspace, measured on the robot. rad/s, except the leg length (m/s).
KANGAROO_REAL_LEG_VEL_LIMITS = {
  r"leg_.*_1_joint": 11.83,  # hip yaw
  r"leg_.*_2_joint": 7.927,  # hip pitch
  r"leg_.*_3_joint": 13.51,  # hip roll
  r"leg_.*_length_joint": 3.074,
  r"leg_.*_4_joint": 13.37,  # ankle pitch
  r"leg_.*_5_joint": 23.89,  # ankle roll
}


def _replace_leg_actuators(cfg: ManagerBasedRlEnvCfg, fn) -> None:
  """Apply ``fn(actuator_cfg) -> actuator_cfg`` to every leg actuator config."""
  robot_cfg = cfg.scene.entities["robot"]
  assert robot_cfg.articulation is not None
  actuators = tuple(
    fn(a) if any(e.startswith("leg_") for e in a.target_names_expr) else a
    for a in robot_cfg.articulation.actuators
  )
  # Copy, the articulation config is shared between robot variants.
  robot_cfg.articulation = replace(robot_cfg.articulation, actuators=actuators)


def _add_backlash(cfg: ManagerBasedRlEnvCfg, target_expr: str, backlash: float) -> None:
  """Swap the actuator of ``target_expr`` for an explicit PD with backlash.

  Same gains, armature, friction and effort limit. The backlash value is the
  initial one, a ``randomize_backlash`` event should resample it.
  """
  bl_fields = {f.name for f in fields(BacklashPdActuatorCfg)}
  found = []

  def fn(act):
    if act.target_names_expr != (target_expr,):
      return act
    found.append(act)
    if isinstance(act, BacklashPdActuatorCfg):
      return replace(act, backlash=backlash)
    kwargs = {f.name: getattr(act, f.name) for f in fields(act) if f.name in bl_fields}
    if kwargs.get("effort_limit") is None:
      kwargs.pop("effort_limit", None)
    return BacklashPdActuatorCfg(**kwargs, backlash=backlash)

  _replace_leg_actuators(cfg, fn)
  assert len(found) == 1, f"Expected one actuator config for {target_expr}."


def _limit_leg_speeds(
  cfg: ManagerBasedRlEnvCfg,
  velocity_limits: dict[str, float],
  full_torque_ratio: float = 0.8,
) -> None:
  """Make the leg actuators unable to drive their joints past the speed limits.

  MuJoCo position actuators have a constant force range, so the simulation lets
  a joint spin at any speed. Each leg actuator is replaced by an explicit PD
  (same gains, armature, friction and effort limit; the hip roll keeps its
  backlash) whose driving torque falls linearly from the full effort limit at
  ``full_torque_ratio`` x limit to zero at the limit. Braking is unaffected.
  Must be called after the robot entity (and any backlash swap) is set.
  """
  robot_cfg = cfg.scene.entities["robot"]
  assert robot_cfg.articulation is not None
  pd_fields = {f.name for f in fields(SpeedLimitedPdActuatorCfg)}
  remaining = dict(velocity_limits)
  actuators = []
  for act in robot_cfg.articulation.actuators:
    expr = act.target_names_expr
    if len(expr) == 1 and expr[0] in remaining:
      limit = remaining.pop(expr[0])
      if isinstance(act, BacklashPdActuatorCfg):
        act = replace(act, velocity_limit=limit, full_torque_ratio=full_torque_ratio)
      else:
        kwargs = {
          f.name: getattr(act, f.name) for f in fields(act) if f.name in pd_fields
        }
        if kwargs.get("effort_limit") is None:
          kwargs.pop("effort_limit", None)
        act = SpeedLimitedPdActuatorCfg(
          **kwargs, velocity_limit=limit, full_torque_ratio=full_torque_ratio
        )
    actuators.append(act)
  assert not remaining, f"No actuator config found for {sorted(remaining)}."
  # Copy, the articulation config is shared between robot variants.
  robot_cfg.articulation = replace(robot_cfg.articulation, actuators=tuple(actuators))


# Minimum surface distance (m) the policy is asked to keep between both feet.
FEET_SAFETY_MARGIN = 0.04


def _add_hip_roll_backlash(
  cfg: ManagerBasedRlEnvCfg,
  backlash_range: tuple[float, float] = HIP_ROLL_BACKLASH_RANGE,
) -> None:
  """Replace the hip roll actuators by an explicit PD with backlash (dead zone).

  Must be called after the robot entity is set, since it edits its articulation.
  """
  robot_cfg = cfg.scene.entities["robot"]
  assert robot_cfg.articulation is not None
  actuators = []
  replaced = 0
  for act in robot_cfg.articulation.actuators:
    if act.target_names_expr == (REGEX_HIP_ROLL_JOINTS,):
      act = BacklashPdActuatorCfg(
        target_names_expr=act.target_names_expr,
        backlash=backlash_range[1],
        **KANGAROO_HIP_ROLL_PARAMS,
      )
      replaced += 1
    actuators.append(act)
  assert replaced == 1, "Expected exactly one hip roll actuator config."
  # Copy, the articulation config is shared between robot variants.
  robot_cfg.articulation = replace(robot_cfg.articulation, actuators=tuple(actuators))

  # Resampled every episode, independently per leg.
  cfg.events["hip_roll_backlash"] = EventTermCfg(
    mode="reset",
    func=mdp.randomize_backlash,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "backlash_range": backlash_range,
    },
  )


def _add_feet_safety_margin(
  cfg: ManagerBasedRlEnvCfg, margin: float = FEET_SAFETY_MARGIN
) -> None:
  """Ask the policy to keep a safety gap between the real foot geometries.

  The oversized foot "avoidance" capsules used to collide physically, acting as
  bumpers that push the feet apart in sim but do not exist on the real robot. They
  are made non-colliding and replaced by a graded distance penalty on the real
  sole + ankle capsules. Real foot contacts are still penalized by
  "self_collisions".

  Must be called after the robot entity is set, since it edits its collisions.
  """
  robot_cfg = cfg.scene.entities["robot"]
  robot_cfg.collisions = tuple(robot_cfg.collisions) + (
    CollisionCfg(
      geom_names_expr=(r".*_foot_avoidance_collision_\d+$",),
      contype=0,
      conaffinity=0,
      condim=1,
      priority=0,
      disable_other_geoms=False,
    ),
  )

  cfg.rewards["feet_proximity"] = RewardTermCfg(
    func=mdp.feet_proximity,
    weight=-2.0,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "left_geom_names": (
        r"^left_foot\d+_collision$",
        r"^leg_left_ankle_(bar_)?collision$",
      ),
      "right_geom_names": (
        r"^right_foot\d+_collision$",
        r"^leg_right_ankle_(bar_)?collision$",
      ),
      "margin": margin,
    },
  )


def pal_kangaroo_baseline_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()
  cfg.scene.entities = {"robot": get_kangaroo_robot_cfg()}
  cfg.sim.nconmax = None
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.mujoco.timestep = 0.002
  cfg.decimation = 10

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision"
    for side in ("left", "right")
    for i in [0, 2, 4, 6, 8, 10]
  )
  actuated_joints = REGEX_ALL_ACTUATED_JOINTS  # Exclude femur and knee joints.

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(leg_left_5_link|leg_right_5_link)$",  # subtree so foot link is included
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  body_ground_cfg = ContactSensorCfg(
    name="body_ground_contact",
    primary=ContactMatch(
      mode="body",
      pattern=REGEX_FEMUR_AND_KNEE_LINKS,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  # Remove the default terrain scan sensor
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "terrain_scan")

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
    body_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_ACTUATOR_NAMES

  cfg.viewer.body_name = "pelvis_2_link"

  assert cfg.commands is not None
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  # Wire foot height scan to per-foot sites.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in site_names
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  # -- Observations

  cfg.observations["actor"].terms["height_scan"] = None
  cfg.observations["critic"].terms["height_scan"] = None
  cfg.observations["actor"].terms["base_lin_vel"] = None
  cfg.observations["actor"].terms["projected_gravity"] = None
  cfg.observations["actor"].terms["imu_projected_gravity"] = ObservationTermCfg(
    func=mdp.imu_projected_gravity,
    params={"sensor_name": "robot/imu_quat"},
    noise=Unoise(n_min=-0.05, n_max=0.05),
  )
  cfg.observations["critic"].terms["imu_projected_gravity"] = ObservationTermCfg(
    func=mdp.imu_projected_gravity,
    params={"sensor_name": "robot/imu_quat"},
  )
  cfg.observations["critic"].terms["base_lin_acc"] = ObservationTermCfg(
    func=mdp.builtin_sensor,
    params={"sensor_name": "robot/imu_lin_acc"},
  )
  cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.5, n_max=0.5)

  ### Disabling the use of history length as we haven't seen much improvements with it
  ### Moreover, our best policy #62 doesn't use any history length
  # cfg.observations["actor"].history_length = 5  # Keep last 5 frames
  # cfg.observations["critic"].history_length = 5  # Keep last 5 frames

  # -- Events

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("pelvis_2_link",)

  # Domain Randomization for joint friction
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.dof_frictionloss,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "add",
      "ranges": {
        r"leg_.*_1_joint": (-0.1, 0.1),
        r"leg_.*_2_joint": (-0.25, 0.25),
        r"leg_.*_3_joint": (-0.2, 0.2),
        r"leg_.*_4_joint": (-0.15, 0.15),
        r"leg_.*_5_joint": (-0.1, 0.1),
        r"^(?!(?:leg_.*_1_joint|leg_.*_2_joint|leg_.*_3_joint|leg_.*_4_joint|leg_.*_5_joint)$).*": (
          -0.008,
          0.008,
        ),
      },
      "shared_random": False,
    },
  )
  # Domain Randomization for joint damping
  cfg.events["joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.dof_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "add",
      "ranges": {
        r"leg_.*_1_joint": (-0.2, 0.2),
        r"leg_.*_2_joint": (-0.2, 0.2),
        r"leg_.*_3_joint": (-0.1, 0.1),
        r"leg_.*_4_joint": (-0.1, 0.1),
        r"leg_.*_5_joint": (-0.1, 0.1),
      },
      "shared_random": False,
    },
  )
  # Domain Randomization for joint armature
  cfg.events["joint_armature"] = EventTermCfg(
    mode="startup",
    func=dr.dof_armature,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "add",
      "ranges": {
        r"leg_.*_1_joint": (-0.1, 0.1),
        r"leg_.*_2_joint": (-0.25, 0.25),
        r"leg_.*_3_joint": (-0.075, 0.075),
        r"leg_.*_4_joint": (-0.05, 0.05),
        r"leg_.*_5_joint": (-0.005, 0.005),
        r"leg_.*_length_joint": (-0.5, 0.5),
      },
      "shared_random": False,
    },
  )
  cfg.events["encoder_bias"].params["asset_cfg"].joint_names = [
    r"^(?!leg_.*_length_.*$).*"
  ]
  cfg.events["leg_length_encoder_bias"] = EventTermCfg(
    mode="startup",
    func=dr.encoder_bias,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=[REGEX_LEG_LENGTH_JOINTS_ONLY]),
      "bias_range": (-0.005, 0.005),
    },
  )

  # -- Rewards

  cfg.rewards["pose"].params["asset_cfg"].joint_names = (actuated_joints,)
  cfg.rewards["pose"].params["std_standing"] = {actuated_joints: 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r"leg_.*_1_.*": 0.15,
    r"leg_.*_2_.*": 0.3,  # pitch
    r"leg_.*_3_.*": 0.15,
    r"leg_.*_length_.*": 0.1,  # length
    r"leg_.*_4_.*": 0.25,
    r"leg_.*_5_.*": 0.1,
    # Waist.
    r"pelvis_1.*": 0.08,
    r"pelvis_2.*": 0.2,
    # Arms.
    r"arm_.*_1_.*": 0.2,  # pitch
    r"arm_.*_4_.*": 0.2,  # elbow
    r"arm_.*_(?![14]_joint)\d+_joint": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r"leg_.*_1_.*": 0.2,
    r"leg_.*_2_.*": 0.5,
    r"leg_.*_3_.*": 0.2,
    r"leg_.*_length_.*": 0.15,
    r"leg_.*_4_.*": 0.35,
    r"leg_.*_5_.*": 0.15,
    # Waist.
    r"pelvis_1.*": 0.08,
    r"pelvis_2.*": 0.3,
    # Arms.
    r"arm_.*_1_.*": 0.4,
    r"arm_.*_4_.*": 0.35,
    r"arm_.*_(?![14]_joint)\d+_joint": 0.15,
  }
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("pelvis_2_link",)
  cfg.rewards["upright"].weight = 2.0
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("pelvis_2_link",)
  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names
  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["air_time"].weight = 0.25
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name},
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
  cfg.rewards["joint_vel_limits"] = RewardTermCfg(
    func=mdp.joint_vel_limits,
    weight=-10.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(REGEX_LEG_LENGTH_JOINTS_ONLY,)),
      "velocity_limits": {REGEX_LEG_LENGTH_JOINTS_ONLY: (-1.6, 1.6)},
    },
  )

  ## Metrics
  cfg.metrics = {
    "joint_vel_mag": MetricsTermCfg(
      func=mdp.joint_velocity_magnitude,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "joint_acc_mag": MetricsTermCfg(
      func=mdp.joint_accelerations_magnitude,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "joint_torque_mag": MetricsTermCfg(
      func=mdp.joint_torques_magnitude,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "action_rate_l2": MetricsTermCfg(func=mdp.action_rate_l2, params={}),
    "action_acc_l2": MetricsTermCfg(func=mdp.action_acc_l2, params={}),
    "max_feet_delta_vel_along_gravity": MetricsTermCfg(
      func=mdp.max_feet_delta_velocity_along_gravity,
      params={"asset_cfg": SceneEntityCfg("robot", site_names=site_names)},
    ),
  }

  # # All except leg length joints
  # cfg.rewards["joint_accel"] = RewardTermCfg(
  #     func=mdp.joint_acc_l2,
  #     weight=-1.0e-8,
  #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
  # )

  # cfg.curriculum["joint_accel"] = CurriculumTermCfg(
  #   func=mdp.reward_curriculum,
  #   params={"reward_name": "joint_accel",
  #           "stages": [
  #               {"step": 0, "weight": 0.0 },
  #               {"step": 2000 * 24, "weight": -1.0e-8},
  #               {"step": 8000 * 24, "weight": -1.0e-7},
  #               {"step": 15000 * 24, "weight": -1.0e-6},
  #           ],
  #   },
  # )

  # -- Terminations

  cfg.terminations["illegal_contacts"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": "body_ground_contact"},
  )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def pal_kangaroo_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics custom rough terrain velocity configuration."""

  ### GENERAL CONFIGURATION

  cfg = pal_kangaroo_baseline_env_cfg(play=play)

  # nconmax is the max number of contacts that will be generated at runtime
  # due to https://github.com/google-deepmind/mujoco_warp/blob/c62864ed2bf816c0a724d4cbf153921188f78eae/mujoco_warp/_src/io.py#L649-L660
  # for collision-rich envs, it is recommended to be manually set through experimentation
  cfg.sim.nconmax = 200
  # To avoid memory issues when allocating EPA buffer
  cfg.sim.mujoco.ccd_iterations = 100

  ### SENSORS

  # Idealized 1.0x1.0 m elevation map around the robot
  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="pelvis_2_link", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.0, 1.0), resolution=0.05),
    max_distance=2.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),  # Terrain only.
    debug_vis=True,
  )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (terrain_scan,)

  ### OBSERVATIONS

  # The default scan was deleted, we add a custom one, only to the critic
  cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
    func=mdp.height_scan,
    params={"sensor_name": "terrain_scan"},
    scale=1 / terrain_scan.max_distance,
  )

  ### COMMANDS

  # Easy starting velocity
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, mdp.UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-0.5, 0.5)
  twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

  # Delete the speed curriculum altogether
  # del cfg.curriculum["command_vel"]
  command_vel_curriculum = cfg.curriculum["command_vel"]
  assert isinstance(command_vel_curriculum, CurriculumTermCfg)
  command_vel_curriculum.params["velocity_stages"] = [
    {
      "step": 0,
      "lin_vel_x": (-0.5, 0.5),
      "lin_vel_y": (-0.5, 0.5),
      "ang_vel_z": (-1.0, 1.0),
    },
    {"step": 5000 * 24, "lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-1.0, 1.0)},
    {"step": 10000 * 24, "lin_vel_x": (-2.0, 2.0)},
    {"step": 15000 * 24, "lin_vel_x": (-2.0, 3.0)},
    {"step": 20000 * 24, "lin_vel_x": (-2.0, 4.0)},
    {"step": 25000 * 24, "lin_vel_x": (-2.0, 5.0)},
  ]

  ### REWARDS

  # More human-like air time and stronger, specially important with obstacles
  cfg.rewards["air_time"].weight = 1.0
  cfg.rewards["air_time"].params["threshold_min"] = 0.1
  cfg.rewards["air_time"].params["threshold_max"] = 0.4
  cfg.rewards["air_time"].params["command_threshold"] = 0.1

  # Reduce upright std, to have torso stance more stable
  cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

  # Velocity tracking with a std that grows with the commanded speed:
  # sigma = max(std, std_per_mps * |cmd_xy|). The floor stays tight so the reward is
  # discriminative at low speed; above ~1.3 m/s it widens so high-speed commands
  # still give a gradient (with a fixed sqrt(0.1) std, running at 3 m/s on a
  # 4 m/s command scored the same ~0 as standing still).
  cfg.rewards["track_linear_velocity"].func = mdp.track_linear_velocity_speed_scaled
  cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)
  cfg.rewards["track_linear_velocity"].params["std_per_mps"] = 0.25
  # Floor kept at the mjlab default sqrt(0.5); only widens above ~2.8 m/s, when the
  # roll/pitch rates of a running gait start to dominate the error.
  cfg.rewards["track_angular_velocity"].func = mdp.track_angular_velocity_speed_scaled
  cfg.rewards["track_angular_velocity"].params["std_per_mps"] = 0.25

  # Human-like arm swing: shoulder pitch in counter-phase with the legs, amplitude
  # proportional to the forward command (0.2 rad per m/s, capped at 0.5 rad).
  # Signs give "forward" motion: +leg_*_2 moves the foot back, +arm_left_1 moves the
  # left hand back and +arm_right_1 moves the right hand forward.
  cfg.rewards["arm_swing"] = RewardTermCfg(
    func=mdp.arm_swing,
    weight=0.5,
    params={
      "command_name": "twist",
      "hip_joint_names": ("leg_left_2_joint", "leg_right_2_joint"),
      "shoulder_joint_names": ("arm_left_1_joint", "arm_right_1_joint"),
      "hip_flexion_signs": (-1.0, -1.0),
      "shoulder_flexion_signs": (-1.0, 1.0),
      "std": 0.15,
      "amplitude_per_mps": 0.2,
      "max_amplitude": 0.5,
      "hip_flexion_ref": 0.25,
      # Elbows (+arm_*_4 bends both): flex on the forward swing, open on the back
      # swing, and bend more with speed (0.1 rad per m/s, capped at 0.4 rad).
      "elbow_joint_names": ("arm_left_4_joint", "arm_right_4_joint"),
      "elbow_flexion_signs": (1.0, 1.0),
      "elbow_swing_ratio": 0.5,
      "elbow_bend_per_mps": 0.1,
      "max_elbow_bend": 0.4,
      # Torso yaw (pelvis_2, +q brings the left shoulder forward) counter-rotates
      # against the hips: 0.05 rad per m/s, capped at 0.15 rad. Torso roll
      # (pelvis_1) is left to the upright and pose rewards to keep the head stable.
      "torso_yaw_joint_name": "pelvis_2_joint",
      "torso_yaw_sign": -1.0,
      "torso_yaw_per_mps": 0.05,
      "max_torso_yaw": 0.15,
      "torso_yaw_std": 0.05,
      "command_threshold": 0.1,
    },
  )
  # Let the shoulder pitch and elbow leave the default pose enough to swing.
  cfg.rewards["pose"].params["std_walking"][r"arm_.*_1_.*"] = 0.35
  cfg.rewards["pose"].params["std_running"][r"arm_.*_1_.*"] = 0.6
  cfg.rewards["pose"].params["std_walking"][r"arm_.*_4_.*"] = 0.3
  cfg.rewards["pose"].params["std_running"][r"arm_.*_4_.*"] = 0.55

  # Sim2real: hip roll backlash + safety gap between the feet (feet collided on
  # the real robot at ~3.5 m/s).
  _add_hip_roll_backlash(cfg)
  _add_feet_safety_margin(cfg)

  ### EVENTS

  # Safer spawning close to the center (to avoid directly spawning unbalanced most of the time)
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.2, 0.2),
    "y": (-0.2, 0.2),
    "z": (0.01, 0.05),
    "yaw": (-3.14, 3.14),
  }

  ### CURRICULUM

  # Terrain

  # TODO: review fairness of the curriculum (https://github.com/mujocolab/mjlab/issues/934)
  cfg.curriculum["terrain_levels"].func = mdp.terrain_levels_vel

  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.terrain_generator is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(4.0, 4.0),
    num_rows=12,
    border_width=20.0,
    curriculum=True,  # one column per sub-terrain; num_cols is ignored
    add_lights=False,
    sub_terrains={
      "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.2),
      # Fine gravel-like ground: many tiny boxes scattered over a floor.
      "pebbles": terrain_gen.BoxRandomSpreadTerrainCfg(
        proportion=0.2,
        num_boxes=350,
        box_width_range=(0.02, 0.05),
        box_length_range=(0.02, 0.05),
        box_height_range=(0.02, 0.05),
        box_yaw_range=(0.0, 360.0),
        add_floor=True,
        platform_width=0.6,
        border_width=0.0,
      ),
      # Sparse medium obstacles to step over / around.
      "random_boxes": terrain_gen.BoxRandomSpreadTerrainCfg(
        proportion=0.2,
        num_boxes=30,
        box_width_range=(0.2, 0.6),
        box_length_range=(0.2, 0.6),
        box_height_range=(0.02, 0.12),
        box_yaw_range=(0.0, 360.0),
        add_floor=True,
        platform_width=0.6,
        border_width=0.0,
      ),
      # Fine uneven ground: small cells, low relief.
      "random_grid_fine": terrain_gen.BoxRandomGridTerrainCfg(
        proportion=0.1,
        grid_width=0.25,
        grid_height_range=(0.01, 0.04),
        platform_width=0.6,
        border_width=0.25,
        merge_similar_heights=True,
        height_merge_threshold=0.01,
        max_merge_distance=3,
      ),
      # Coarse uneven ground: foot-sized cells, larger steps between them.
      "random_grid_coarse": terrain_gen.BoxRandomGridTerrainCfg(
        proportion=0.1,
        grid_width=0.5,
        grid_height_range=(0.01, 0.07),
        platform_width=0.6,
        border_width=0.25,
        merge_similar_heights=True,
        height_merge_threshold=0.02,
        max_merge_distance=3,
      ),
      # Discrete obstacles
      "hf_discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
        proportion=0.1,
        obstacle_width_range=(0.3, 0.8),
        obstacle_height_range=(0.01, 0.06),
        num_obstacles=100,
        platform_width=0.5,
        border_width=0.1,
        base_thickness_ratio=0.5,
      ),
      # Natural ondulation fractal noise
      "perlin_noise": terrain_gen.HfPerlinNoiseTerrainCfg(
        proportion=0.1,
        height_range=(0.02, 0.2),
        resolution=0.10,
        scale=5.0,
      ),
      # Basic stairs, one descending + one ascending.
      # Pyramid: spawn on top platform, walk down. Inverted: spawn at bottom, walk up.
      # "stairs_down": terrain_gen.BoxPyramidStairsTerrainCfg(
      #   proportion=0.1,
      #   step_height_range=(0.02, 0.1),
      #   step_width=0.35,
      #   platform_width=0.6,
      #   border_width=0.1,
      # ),
      # "stairs_up": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
      #   proportion=0.1,
      #   step_height_range=(0.02, 0.1),
      #   step_width=0.35,
      #   platform_width=0.6,
      #   border_width=0.1,
      # ),
    },
  )

  # PLAY
  if play:
    # Disable terrain curriculum.
    assert cfg.curriculum is not None
    assert "terrain_levels" in cfg.curriculum
    del cfg.curriculum["terrain_levels"]

  return cfg


def pal_kangaroo_run_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO street-running velocity configuration.

  Same as the rough configuration (rewards, commands, speed curriculum) but with
  street-like terrain whose hardest level is still runnable at 4-4.5 m/s. Meant to be
  trained from scratch or fine-tuned from a rough-terrain checkpoint.

  At running speed the robot crosses a 4 m tile every second, so it keeps running
  onto neighbouring tiles of other types and harder rows: the terrain curriculum
  does not control what a runner sees. Every sub-terrain is therefore capped at
  street-level relief at difficulty 1 (gravel, uneven paving, kerb-like steps,
  debris, gentle undulations and street-grade slopes), instead of the 12-20 cm
  obstacles of the rough terrain.
  """
  cfg = pal_kangaroo_rough_env_cfg(play=play)

  assert cfg.scene.terrain is not None
  terrain_generator = cfg.scene.terrain.terrain_generator
  assert terrain_generator is not None

  # Wider flat border: a runner covers up to ~100 m per 20 s episode, so it stays
  # inside the terrain footprint (out_of_terrain_bounds) for most of the episode.
  terrain_generator.border_width = 30.0

  # Heights below are the values at difficulty 1 (rows are interpolated linearly
  # from the low end; box spreads scale height by 0.2-1.0 and count by 0.5-1.0).
  terrain_generator.sub_terrains = {
    "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),
    # Gravel / loose stones.
    "gravel": terrain_gen.BoxRandomSpreadTerrainCfg(
      proportion=0.15,
      num_boxes=350,
      box_width_range=(0.02, 0.05),
      box_length_range=(0.02, 0.05),
      box_height_range=(0.01, 0.03),
      box_yaw_range=(0.0, 360.0),
      add_floor=True,
      platform_width=0.6,
      border_width=0.0,
    ),
    # Uneven paving slabs / cobblestones.
    "uneven_pavement": terrain_gen.BoxRandomGridTerrainCfg(
      proportion=0.15,
      grid_width=0.4,
      grid_height_range=(0.005, 0.025),
      platform_width=0.6,
      border_width=0.25,
      merge_similar_heights=True,
      height_merge_threshold=0.01,
      max_merge_distance=3,
    ),
    # Kerb-like steps, sidewalk edges, slabs.
    "kerbs": terrain_gen.HfDiscreteObstaclesTerrainCfg(
      proportion=0.10,
      obstacle_width_range=(0.4, 1.0),
      obstacle_height_range=(0.01, 0.05),
      num_obstacles=60,
      platform_width=0.5,
      border_width=0.1,
      base_thickness_ratio=0.5,
    ),
    # Sparse low debris (lids, branches, bumps).
    "debris": terrain_gen.BoxRandomSpreadTerrainCfg(
      proportion=0.10,
      num_boxes=20,
      box_width_range=(0.1, 0.4),
      box_length_range=(0.1, 0.4),
      box_height_range=(0.01, 0.04),
      box_yaw_range=(0.0, 360.0),
      add_floor=True,
      platform_width=0.6,
      border_width=0.0,
    ),
    # Gentle ground undulation (worn asphalt, park paths).
    "undulations": terrain_gen.HfPerlinNoiseTerrainCfg(
      proportion=0.10,
      height_range=(0.01, 0.06),
      resolution=0.10,
      scale=5.0,
    ),
    # Street-grade slopes, up to 12 % (steep street), uphill and downhill.
    "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
      proportion=0.075,
      slope_range=(0.0, 0.12),
      platform_width=1.0,
      inverted=False,
      border_width=0.25,
    ),
    "slope_down": terrain_gen.HfPyramidSlopedTerrainCfg(
      proportion=0.075,
      slope_range=(0.0, 0.12),
      platform_width=1.0,
      inverted=True,
      border_width=0.25,
    ),
  }

  ### COMMANDS

  # Lateral and yaw commands shrink with forward speed: full range up to 1.5 m/s,
  # a quarter of it from 4 m/s (+-0.25 m/s lateral, +-0.25 rad/s yaw, i.e. a ~16 m
  # turning radius). Running at 4-5 m/s while side-stepping at 1 m/s and turning at
  # 1 rad/s is neither realistic nor learnable. The 20 % forward-only envs inherited
  # from mjlab (rel_forward_envs) still get pure straight-line commands.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, mdp.UniformVelocityCommandCfg)
  twist_cmd = mdp.SpeedCoupledVelocityCommandCfg(
    **{f.name: getattr(twist_cmd, f.name) for f in fields(twist_cmd) if f.init},
    coupling_start=1.5,
    coupling_end=4.0,
    min_scale=0.25,
  )
  twist_cmd.ranges.lin_vel_x = (-2.0, 3.0)
  twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
  cfg.commands["twist"] = twist_cmd

  # Speed curriculum for fine-tuning from a rough checkpoint at ~15000 iterations
  # (the checkpoint restores the step counter, so stages are absolute): 3 m/s right
  # away, 4 m/s at 17000 and 4.5 m/s from 20000. Capped at 4.5 m/s: with the real
  # leg speed limits (below) the ankle pitch is already at its limit around 4 m/s
  # with the current gait, and ~5 m/s would need ~17 rad/s there (limit 13.37).
  # Not meant for training from scratch, which would start at 3 m/s.
  command_vel_curriculum = cfg.curriculum["command_vel"]
  assert isinstance(command_vel_curriculum, CurriculumTermCfg)
  command_vel_curriculum.params["velocity_stages"] = [
    {
      "step": 0,
      "lin_vel_x": (-2.0, 3.0),
      "lin_vel_y": (-1.0, 1.0),
      "ang_vel_z": (-1.0, 1.0),
    },
    {"step": 17000 * 24, "lin_vel_x": (-2.0, 4.0)},
    {"step": 20000 * 24, "lin_vel_x": (-2.0, 4.5)},
  ]

  ### REWARDS

  # Air time and arm swing are switched on by the *command*, so a robot that steps
  # in place swinging its arms under a 4.8 m/s command still collected them: that
  # out-earned running at 4.5 m/s (6.21 vs 6.09 per step for checkpoint 23500) and
  # the policy learned to give up above ~4.6 m/s. Both are now scaled by the
  # fraction of the commanded speed actually achieved (no change below 0.5 m/s).
  # The arm swing stays purely cosmetic: it can no longer compete with tracking.
  gate = {"gate_start_speed": 0.5, "gate_full_speed": 1.0}
  cfg.rewards["air_time"].func = mdp.feet_air_time_progress_gated
  cfg.rewards["air_time"].params.update(gate)
  cfg.rewards["arm_swing"].func = mdp.arm_swing_progress_gated
  cfg.rewards["arm_swing"].params.update(gate)

  # Slightly tighter speed tracking at high speed (sigma 0.9 instead of 1.125 at
  # 4.5 m/s), so undershooting the command costs more. The low-speed floor is
  # unchanged (identical below ~1.6 m/s).
  cfg.rewards["track_linear_velocity"].params["std_per_mps"] = 0.2

  # Foot separation, more important when running: the legs flex at high speed
  # (beyond the modelled hip-roll backlash) and the feet swing closer. The margin
  # grows with the actual speed: 4 cm standing, 6 cm at 2.5 m/s, 8 cm at 5 m/s.
  cfg.rewards["feet_proximity"].weight = -3.0
  cfg.rewards["feet_proximity"].params["margin_per_mps"] = 0.008

  # Foot against the other leg's shin (tibia, knee_link capsules): feet_proximity
  # only checks foot against foot. On the robot the inner/front ankle hit the other
  # tibia at 2.5 m/s, while the simulated policy keeps ~7-8 cm there. The margin
  # is larger than that, so the policy learns more clearance than the real legs
  # take away: 6 cm standing, 11 cm at 2.5 m/s, 15 cm at 4.5 m/s.
  for foot_side, shin_side in (("left", "right"), ("right", "left")):
    cfg.rewards[f"{foot_side}_foot_{shin_side}_shin_proximity"] = RewardTermCfg(
      func=mdp.feet_proximity,
      weight=-2.0,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "left_geom_names": (
          rf"^{foot_side}_foot\d+_collision$",
          rf"^leg_{foot_side}_ankle_(bar_)?collision$",
        ),
        "right_geom_names": (rf"^leg_{shin_side}_knee_(bar_)?collision$",),
        "margin": 0.06,
        "margin_per_mps": 0.02,
        "log_name": f"{foot_side}_foot_{shin_side}_shin",
      },
    )

  # Real transmission speed limits of the legs (worst case "min" over the joint
  # workspace, measured on the robot; the generic 3.87 rad/s of the URDF is not
  # used). With the first run policy at ~3.9 m/s the ankle pitch (leg_*_4) peaked
  # at 1.07x and the hip pitch (leg_*_2) at 0.82x their limit, since MuJoCo
  # position actuators can drive a joint at any speed. They are now enforced:
  # - Physically: the leg actuators lose their driving torque between 80 % and
  #   100 % of the limit (braking unaffected), so a gait relying on faster joints
  #   simply does not work in simulation, as on the robot.
  # - As a penalty: joint_vel_limits above 90 % of the limit, so the policy learns
  #   to stay clear of the torque drop instead of only running into it.
  # The leg length limit replaces the previous 1.6 m/s estimate (this task only).
  # Leg sloppiness (before the speed limit swap, which keeps the backlash). On the
  # real robot the inner/front ankle of the swing foot hit the other leg's tibia
  # while running at 2.5 m/s, while in simulation the gap never went below ~7 cm:
  # the real legs track their targets much more loosely than the simulated ones.
  # - Hip roll backlash up to 0.06 rad (was 0.04) and hip yaw backlash up to
  #   0.03 rad (was none), both resampled per episode and per leg.
  _add_backlash(cfg, "leg_.*_1_joint", backlash=0.03)
  cfg.events["hip_roll_backlash"].params["backlash_range"] = (0.0, 0.06)
  cfg.events["hip_roll_backlash"].params["target_names_expr"] = (REGEX_HIP_ROLL_JOINTS,)
  cfg.events["hip_yaw_backlash"] = EventTermCfg(
    mode="reset",
    func=mdp.randomize_backlash,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "backlash_range": (0.0, 0.03),
      "target_names_expr": ("leg_.*_1_joint",),
    },
  )
  _limit_leg_speeds(cfg, KANGAROO_REAL_LEG_VEL_LIMITS, full_torque_ratio=0.8)
  # - Command latency: 0 to 10 ms (0-5 physics steps of 2 ms), resampled every
  #   policy step, on every leg actuator.
  _replace_leg_actuators(
    cfg,
    lambda a: replace(
      a, delay_min_lag=0, delay_max_lag=5, delay_update_period=cfg.decimation
    ),
  )
  # - Joint stiffness and damping +-20 % per episode and per joint (all leg
  #   actuators are explicit PDs in this task).
  cfg.events["leg_pd_gains"] = EventTermCfg(
    mode="reset",
    func=mdp.randomize_pd_gains_by_target,
    params={
      "kp_range": (0.8, 1.2),
      "kd_range": (0.8, 1.2),
      "target_names_exprs": tuple((e,) for e in KANGAROO_REAL_LEG_VEL_LIMITS),
    },
  )
  cfg.rewards["joint_vel_limits"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=tuple(KANGAROO_REAL_LEG_VEL_LIMITS)
  )
  cfg.rewards["joint_vel_limits"].params["velocity_limits"] = {
    name: (-limit, limit) for name, limit in KANGAROO_REAL_LEG_VEL_LIMITS.items()
  }

  return cfg


def pal_kangaroo_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO walking velocity configuration.

  Meant to be trained from scratch for everyday walking: normal use is -1.0 to
  1.2 m/s forward, and small commands (0.1, 0.3, -0.2 m/s) must be tracked
  precisely. Keeps the robustness settings of the run task (real leg speed limits,
  foot-to-shin margin, backlash, latency and gain randomization, progress-gated air
  time and arm swing), but:

  - Commands: walking speeds instead of the 4.5 m/s running range, with a short
    speed curriculum.
  - Rewards: a narrow tracking kernel on a stride-averaged velocity on top of the
    wide instantaneous one, for precise low-speed tracking.
  - Terrain: the rough-terrain obstacles again (the run task had capped them to
    street level), about 25 % higher at the hardest level, plus constant-grade
    ramps going up and down at increasing inclination.
  """
  cfg = pal_kangaroo_run_env_cfg(play=play)

  ### COMMANDS

  # Normal use is -1.0 to 1.2 m/s forward. Forward goes a bit beyond (1.5 m/s), so
  # 1.2 m/s is not at the edge of the range. Lateral and turning as for walking.
  # Speed curriculum (from scratch): half range first, then the full one.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, mdp.UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-0.5, 0.5)
  twist_cmd.ranges.lin_vel_y = (-0.3, 0.3)
  twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)
  command_vel_curriculum = cfg.curriculum["command_vel"]
  assert isinstance(command_vel_curriculum, CurriculumTermCfg)
  command_vel_curriculum.params["velocity_stages"] = [
    {
      "step": 0,
      "lin_vel_x": (-0.5, 0.5),
      "lin_vel_y": (-0.3, 0.3),
      "ang_vel_z": (-0.5, 0.5),
    },
    {
      "step": 3000 * 24,
      "lin_vel_x": (-1.0, 1.0),
      "lin_vel_y": (-0.5, 0.5),
      "ang_vel_z": (-1.0, 1.0),
    },
    {"step": 6000 * 24, "lin_vel_x": (-1.0, 1.5)},
  ]

  ### REWARDS

  # Precise tracking of small commands. The wide instantaneous term (sigma 0.32
  # m/s below 1.6 m/s) barely separates 0.1 m/s from standing still (0.90 vs 1.0)
  # but gives the gradient needed from scratch, so it stays. A second, narrow
  # term (sigma 0.1 m/s, or 10 % of the command above 1 m/s) rewards the mean
  # speed over about a stride (0.5 s average), so the normal within-stride speed
  # oscillation of walking is not punished: standing on a 0.1 m/s command gives
  # 0.37, 0.05 m/s of error 0.78. The z velocity (bouncing) is left out of it.
  cfg.rewards["track_linear_velocity_precise"] = RewardTermCfg(
    func=mdp.track_linear_velocity_filtered,
    weight=1.5,
    params={
      "command_name": "twist",
      "std": 0.1,
      "std_per_mps": 0.1,
      "time_constant": 0.5,
    },
  )

  ### TERRAIN

  assert cfg.scene.terrain is not None
  terrain_generator = cfg.scene.terrain.terrain_generator
  assert terrain_generator is not None
  # Walking covers at most ~40 m per episode: the rough-terrain border is enough.
  terrain_generator.border_width = 20.0
  # The rough-terrain set (see pal_kangaroo_rough_env_cfg), heights at difficulty 1
  # raised by ~25 %. Ramps: a platform with four planar faces of constant grade,
  # from flat up to 0.3 (16.7 deg, 0.48 m over 1.6 m) at the hardest level. On
  # ramp_down the robot spawns on top, on ramp_up at the bottom of a bowl.
  rough = pal_kangaroo_rough_env_cfg().scene.terrain
  assert rough is not None and rough.terrain_generator is not None
  r = rough.terrain_generator.sub_terrains
  terrain_generator.sub_terrains = {
    "flat": replace(r["flat"], proportion=0.1),
    "pebbles": replace(r["pebbles"], proportion=0.15, box_height_range=(0.02, 0.06)),
    "random_boxes": replace(
      r["random_boxes"], proportion=0.15, box_height_range=(0.02, 0.15)
    ),
    "random_grid_fine": replace(
      r["random_grid_fine"], proportion=0.1, grid_height_range=(0.01, 0.05)
    ),
    "random_grid_coarse": replace(
      r["random_grid_coarse"], proportion=0.1, grid_height_range=(0.01, 0.09)
    ),
    "hf_discrete_obstacles": replace(
      r["hf_discrete_obstacles"], proportion=0.1, obstacle_height_range=(0.01, 0.08)
    ),
    "perlin_noise": replace(
      r["perlin_noise"], proportion=0.1, height_range=(0.02, 0.25)
    ),
    "ramp_down": HfConstantRampTerrainCfg(
      proportion=0.1, slope_range=(0.0, 0.3), platform_width=0.8
    ),
    "ramp_up": HfConstantRampTerrainCfg(
      proportion=0.1, slope_range=(0.0, 0.3), platform_width=0.8, inverted=True
    ),
  }

  return cfg


def _add_walk_carry(
  cfg: ManagerBasedRlEnvCfg,
  library: ArmPoseLibraryCfg,
  payload_bodies: tuple[str, str],
) -> None:
  """Turn a walking config into walk-while-carrying (see the configs below).

  ``library``: arm pose library of the robot model; ``payload_bodies``: (left,
  right) bodies where the carried mass is added. The robot entity and the
  ``joint_pos`` action (scale, actuator names) must already be those of the arm
  model.
  """
  ### COMMANDS

  arm_cmd = mdp.ArmPoseCommandCfg(
    resampling_time_range=(4.0, 8.0), static_episode_prob=0.7, library=library
  )
  cfg.commands["arm_pose"] = arm_cmd
  # More zero-velocity commands (10 % -> 25 % of the resamples): standing still
  # holding a box, at the WBC switch and between walks, is a main use case.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, mdp.SpeedCoupledVelocityCommandCfg)
  twist_cmd.rel_standing_envs = 0.25
  # Turning on the spot (15 % of the resamples before the standing override): with
  # x, y and yaw sampled independently it was almost never trained, and the 7-DoF
  # policy did not turn at all on a pure 0.5 rad/s command.
  twist_cmd.rel_turn_in_place_envs = 0.15
  # Straight backward (15 %), as the forward-only envs (20 %) for forward: walking
  # backward was unstable on the robot, and in simulation the 7-DoF policy shuffled
  # with 0.05 s micro-steps at -0.3 m/s (reaching -0.17 m/s) and had the hardest
  # touchdowns at -0.6 m/s.
  twist_cmd.rel_backward_envs = 0.15
  arm_joints = arm_cmd.library.left_joint_names + arm_cmd.library.right_joint_names
  # Torso posture to hold (pelvis_2 yaw, pelvis_1 roll), as left by the WBC: sampled
  # once per episode, mostly near zero (yaw std 15 deg, clipped at +-30 deg), and
  # the episode starts there. Without it the default-pose reward pulled the torso
  # back to zero yaw while standing.
  pelvis_cmd = mdp.JointPoseCommandCfg()
  cfg.commands["pelvis_pose"] = pelvis_cmd

  ### TERRAIN: easier than the walking task.

  # Carrying a box (feet not visible, payload up to 5 kg on the 7-DoF wrists) the
  # robot walks on floors, thresholds, cables and gentle ramps, not on the walking
  # task's rubble. The 7-DoF policies ended 3-5x more episodes on a knee/femur
  # contact than the 4-DoF run policy (street-level terrain), and the curriculum
  # kept them at the level where they stumble. Same sub-terrains, heights at
  # difficulty 1 about 2/3 of the walking task (below the rough task), ramps up to
  # 0.2 (11 deg) instead of 0.3, and twice as much flat ground.
  assert cfg.scene.terrain is not None
  terrain_generator = cfg.scene.terrain.terrain_generator
  assert terrain_generator is not None
  t = terrain_generator.sub_terrains
  terrain_generator.sub_terrains = {
    "flat": replace(t["flat"], proportion=0.2),
    "pebbles": replace(t["pebbles"], proportion=0.1, box_height_range=(0.02, 0.04)),
    "random_boxes": replace(
      t["random_boxes"], proportion=0.15, box_height_range=(0.02, 0.10)
    ),
    "random_grid_fine": replace(
      t["random_grid_fine"], proportion=0.1, grid_height_range=(0.01, 0.035)
    ),
    "random_grid_coarse": replace(
      t["random_grid_coarse"], proportion=0.1, grid_height_range=(0.01, 0.06)
    ),
    "hf_discrete_obstacles": replace(
      t["hf_discrete_obstacles"], proportion=0.1, obstacle_height_range=(0.01, 0.05)
    ),
    "perlin_noise": replace(
      t["perlin_noise"], proportion=0.05, height_range=(0.02, 0.15)
    ),
    "ramp_down": replace(t["ramp_down"], proportion=0.1, slope_range=(0.0, 0.2)),
    "ramp_up": replace(t["ramp_up"], proportion=0.1, slope_range=(0.0, 0.2)),
  }

  ### ACTIONS: arm targets relative to the arm command.

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  action_kwargs = {
    f.name: getattr(joint_pos_action, f.name)
    for f in fields(joint_pos_action)
    if f.init
  }
  cfg.actions["joint_pos"] = mdp.ArmCommandJointPositionActionCfg(
    **action_kwargs,
    arm_command_name="arm_pose",
    extra_command_names=("pelvis_pose",),
    init_hold_current_pose=True,
  )

  ### EVENTS: payload matching the carrying mode of the episode.

  cfg.events["carry_payload"] = EventTermCfg(
    mode="reset",
    func=mdp.randomize_carry_payload,
    params={
      "command_name": "arm_pose",
      "payload_body_names": payload_bodies,
      "box_mass_range": (0.0, 5.0),
      "object_mass_range": (0.0, 1.0),
    },
  )

  # Start from a standing pose slightly off the default one, as left by the WBC:
  # +-0.05 rad on leg joints, +-2 cm on the leg length (applied after the default
  # joint reset; the arms and pelvis are set by their commands).
  cfg.events["lower_body_start_offset"] = EventTermCfg(
    mode="reset",
    func=mdp.reset_joints_by_offset,
    params={
      "position_range": (-0.05, 0.05),
      "velocity_range": (0.0, 0.0),
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=(
          r"^(?!leg_.*_femur_joint$|leg_.*_knee_joint$|leg_.*_length_joint$)"
          r"leg_.*$",
        ),
      ),
    },
  )
  cfg.events["leg_length_start_offset"] = EventTermCfg(
    mode="reset",
    func=mdp.reset_joints_by_offset,
    params={
      "position_range": (-0.02, 0.02),
      "velocity_range": (0.0, 0.0),
      "asset_cfg": SceneEntityCfg("robot", joint_names=(REGEX_LEG_LENGTH_JOINTS_ONLY,)),
    },
  )

  ### OBSERVATIONS

  for group in ("actor", "critic"):
    cfg.observations[group].terms["arm_command"] = ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "arm_pose"}
    )
    cfg.observations[group].terms["pelvis_command"] = ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "pelvis_pose"}
    )
  cfg.observations["critic"].terms["payload"] = ObservationTermCfg(
    func=mdp.added_body_mass,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=payload_bodies)},
  )

  ### REWARDS

  # The arms hold the commanded pose instead of swinging.
  del cfg.rewards["arm_swing"]
  # Holding a box, the arms must not drift from the commanded pose.
  cfg.rewards["arm_pose_tracking"] = RewardTermCfg(
    func=mdp.arm_pose_tracking,
    weight=1.5,
    params={"command_name": "arm_pose", "std": 0.2},
  )
  # The torso holds its commanded posture (yaw and roll), standing and walking.
  # std 0.1 rad: 3 deg of yaw off gives 0.91, 6 deg 0.69.
  cfg.rewards["pelvis_pose_tracking"] = RewardTermCfg(
    func=mdp.arm_pose_tracking,
    weight=1.0,
    params={"command_name": "pelvis_pose", "std": 0.1},
  )
  # Smooth controller switch: target jumps cost 5x more in the first 0.5 s.
  cfg.rewards["action_rate_after_reset"] = RewardTermCfg(
    func=mdp.action_rate_after_reset, weight=-1.0, params={"duration": 0.5}
  )
  # Constant base height, mostly when standing: the leg-length actuators sag under
  # the robot weight (0.89 -> 0.72 m with the reset-pose targets held), and with a
  # payload crouching lowers the CoM, so the policy sank at zero speed. Height of
  # the root above the stance foot (default pose: 0.895 m), 3 cm tolerance standing
  # (2 cm low -> 0.64), 5 cm moving.
  cfg.rewards["base_height"] = RewardTermCfg(
    func=mdp.base_height_above_feet,
    weight=1.0,
    params={
      "target_height": 0.88,
      "std_standing": 0.03,
      "std_moving": 0.05,
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    },
  )
  # Gait: no fast stepping or stomping, and turning on command. Measured on flat
  # ground with the 7-DoF policy (carry_height_arms_pelvis, iteration 25997) vs the
  # 4-DoF run policy: 4.0-4.8 landings/s with 0.17-0.25 s swings (4-DoF: ~3/s,
  # 0.27-0.35 s), micro-steps of 0.05 s at -0.3 m/s (0.17 m/s reached), 75-88 % of
  # touchdowns faster than 0.5 m/s downward, and no turning at all on a pure
  # 0.5 rad/s command (0.68 rad/s on 1.0).
  # - Air time paid at touchdown, relative to a 0.35 s swing (capped at 0.5 s): the
  #   per-step window reward also paid a cadence of short steps.
  air_time_params = cfg.rewards["air_time"].params
  del cfg.rewards["air_time"]
  cfg.rewards["air_time_landing"] = RewardTermCfg(
    func=mdp.feet_air_time_landing,
    weight=1.0,
    params={
      "sensor_name": air_time_params["sensor_name"],
      "command_name": "twist",
      "target_air_time": 0.35,
      "max_air_time": 0.5,
      "command_threshold": 0.1,
      "gate_start_speed": air_time_params["gate_start_speed"],
      "gate_full_speed": air_time_params["gate_full_speed"],
    },
  )
  # - Stomping: squared downward foot speed at touchdown (1.2 m/s at 4 landings/s
  #   costs ~0.6 per second, 0.5 m/s at 3 landings/s ~0.08).
  cfg.rewards["feet_touchdown_velocity"] = RewardTermCfg(
    func=mdp.feet_touchdown_velocity,
    weight=-0.1,
    params={
      "sensor_name": air_time_params["sensor_name"],
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
      "max_sq": 4.0,
    },
  )
  # - Precise yaw-rate tracking on a stride-averaged yaw rate (sigma 0.15 rad/s),
  #   next to the wide instantaneous term, as for the linear velocity.
  cfg.rewards["track_angular_velocity_precise"] = RewardTermCfg(
    func=mdp.track_angular_velocity_filtered,
    weight=1.5,
    params={
      "command_name": "twist",
      "std": 0.15,
      "std_per_radps": 0.1,
      "time_constant": 0.5,
    },
  )
  # - Angular momentum: roll/pitch only. The vertical component penalized turning
  #   itself, and the yaw inertia while carrying is ~40 % higher on the 7-DoF model
  #   (4.7 vs 3.3 kg m^2 with a 5 kg box).
  cfg.rewards["angular_momentum"].func = mdp.angular_momentum_xy_penalty

  # Default-pose reward on legs only (it pulled the arms and the torso yaw to the
  # default; those track their commands).
  pose = cfg.rewards["pose"]
  legs = r"^(?!leg_.*_femur_joint$|leg_.*_knee_joint$)leg_.*$"
  pose.params["asset_cfg"].joint_names = (legs,)
  pose.params["std_standing"] = {legs: 0.05}
  for key in ("std_walking", "std_running"):
    pose.params[key] = {
      k: v for k, v in pose.params[key].items() if not k.startswith(("arm_", "pelvis_"))
    }
  assert all(n.startswith("arm_") for n in arm_joints)


def pal_kangaroo_walk_carry_grippers_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO (7-DoF arms, grippers) walk-while-carrying config.

  The walking task (speeds, terrain, ramps, robustness), on the grippers model,
  with the arms holding a commanded pose instead of swinging. The default use
  case is walking while holding a box with both arms (up to 5 kg) or a small
  object in one hand:

  - Arm pose command (``arm_pose``): per episode a carrying mode (box, one hand
    left/right, or free arms), starting with the arms at a pose of that mode and
    moving smoothly to new poses of the same mode every 4-8 s. Poses come from a
    library of collision-free poses (forward kinematics, see ``arm_poses``).
  - Arm actions are residuals around the commanded pose (zero action holds it).
    On the robot, the deployer must add the arm command to the arm actions the
    same way, and feed the command to the policy.
  - Payload: 0-5 kg split between both wrists for the box, 0-1 kg in the holding
    hand for one-hand poses, nothing for free arms.
  - Rewards: arm pose tracking replaces the arm swing; the default-pose reward
    only covers legs and pelvis.

  Controller switch (WBC teleoperation -> this policy -> back to WBC): the
  episode starts standing, with legs and pelvis slightly off their default pose
  and the arms at the commanded pose; 70 % of the episodes keep that arm pose for
  the whole episode (as on the robot, where the command is the pose left by the
  WBC). The previous action starts at the one holding the current pose, and
  target jumps are penalized more during the first 0.5 s. On the robot, at the
  switch: arm command = arm joint positions (or the WBC arm targets), kept
  constant; last action = (q - default) / scale for legs and pelvis, 0 for arms.
  """
  cfg = pal_kangaroo_walk_env_cfg(play=play)

  ### ROBOT: grippers model (7-DoF arms), keeping the leg actuator changes.

  robot_cfg = cfg.scene.entities["robot"]
  assert robot_cfg.articulation is not None
  grippers_cfg = get_kangaroo_grippers_robot_cfg()
  assert grippers_cfg.articulation is not None
  robot_cfg.spec_fn = grippers_cfg.spec_fn
  present = {a.target_names_expr for a in robot_cfg.articulation.actuators}
  extra = tuple(
    a for a in grippers_cfg.articulation.actuators if a.target_names_expr not in present
  )
  robot_cfg.articulation = replace(
    robot_cfg.articulation, actuators=robot_cfg.articulation.actuators + extra
  )
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_GRIPPERS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_GRIPPERS_ACTUATOR_NAMES

  # Payload at the wrists.
  _add_walk_carry(
    cfg,
    library=mdp.kangaroo_grippers_arm_pose_library(),
    payload_bodies=("arm_left_7_link", "arm_right_7_link"),
  )
  return cfg


def pal_kangaroo_walk_carry_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO (4-DoF arms, fake forearm) walk-while-carrying config.

  Same task as :func:`pal_kangaroo_walk_carry_grippers_env_cfg` on the default
  4-DoF arm model of the walking task (no robot swap): the arm pose library uses
  the forearm tips as grasp points (a box held between both forearm tips, a small
  object at one tip), and the payload is added at the tips
  (``arm_*_tip_link``). 4 joints per arm leave fewer distinct box poses than the
  7-DoF arms (the mirrored right arm gets per-joint noise, so the library still
  has variety).
  """
  cfg = pal_kangaroo_walk_env_cfg(play=play)
  _add_walk_carry(
    cfg,
    library=mdp.kangaroo_arm_pose_library(),
    payload_bodies=("arm_left_tip_link", "arm_right_tip_link"),
  )
  return cfg


def pal_kangaroo_lower_body_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with lower_body (Legs + Pelvis) rough terrain velocity configuration."""
  cfg = pal_kangaroo_rough_env_cfg(play=play)

  for pose_type in ("std_walking", "std_running"):
    del cfg.rewards["pose"].params[pose_type][r"arm_.*_1_.*"]
    del cfg.rewards["pose"].params[pose_type][r"arm_.*_4_.*"]
    del cfg.rewards["pose"].params[pose_type][r"arm_.*_(?![14]_joint)\d+_joint"]
  del cfg.rewards["arm_swing"]  # No arms.

  cfg.scene.entities = {"robot": get_kangaroo_lower_body_robot_cfg()}
  # The robot entity was replaced: re-apply the robot-level sim2real edits.
  _add_hip_roll_backlash(cfg)
  _add_feet_safety_margin(cfg)

  # Maintain base linear acceleration for the kangaroo lower body policies
  # TODO: Train and test a policy without the base linear acceleration term
  cfg.observations["actor"].terms["base_lin_acc"] = ObservationTermCfg(
    func=mdp.builtin_sensor,
    params={"sensor_name": "robot/imu_lin_acc"},
    noise=Unoise(n_min=-1.0, n_max=1.0),
  )

  # Prevents feet instability
  cfg.rewards["action_rate_l2"].weight = -0.2

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_LOWER_BODY_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_LOWER_BODY_ACTUATOR_NAMES

  return cfg


def pal_kangaroo_stairs_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO rough terrain with straight stairs velocity configuration."""
  cfg = pal_kangaroo_rough_env_cfg(play=play)

  ### SENSORS

  # The tibia brushing stair noses is expected (the actor is blind and feels risers
  # with the shins): only the femur stays an illegal contact, tibia contacts are
  # penalized instead (see "shin_contacts" reward).
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "body_ground_contact":
      assert isinstance(sensor, ContactSensorCfg)
      sensor.primary.pattern = r"^(leg_left_femur_link|leg_right_femur_link)$"

  shin_ground_cfg = ContactSensorCfg(
    name="shin_ground_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(leg_left_knee_link|leg_right_knee_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=cfg.decimation,  # Every physics substep of the policy step
  )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (shin_ground_cfg,)

  ### COMMANDS

  # More forward-only commands (x > 0, y = yaw = 0) for pure stair traversal
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, mdp.UniformVelocityCommandCfg)
  twist_cmd.rel_forward_envs = 0.55  # 50 % of envs (after the standing envs override)
  twist_cmd.heading_command = False
  twist_cmd.rel_heading_envs = 0.0
  del twist_cmd.ranges.heading

  ### REWARDS

  # Higher swing apex so 20 cm risers aren't penalized
  # (foot_clearance intentionally untouched: increasing it goes unstable)
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.25

  # Mild penalty for tibia-terrain contact (no longer a termination).
  # With force history the cost is the number of substeps (0..decimation) with a
  # shin contact above force_threshold, i.e. proportional to contact duration.
  cfg.rewards["shin_contacts"] = RewardTermCfg(
    func=mdp.self_collision_cost,  # generic: counts contacts of the given sensor
    weight=(-1.0 / cfg.decimation),  # -1.0 per fully-in-contact policy step
    params={"sensor_name": shin_ground_cfg.name, "force_threshold": 10.0},
  )

  ### EVENTS

  # On straight staircases spawn facing the stairs: at the bottom facing the up
  # flight (+x), on the landing facing either down flight (+x or -x).
  cfg.events["reset_base"].func = mdp.reset_root_state_terrain_yaw
  cfg.events["reset_base"].params["terrain_yaw"] = {
    "straight_stairs_up": (0.0,),
    "straight_stairs_down": (0.0, math.pi),
  }
  cfg.events["reset_base"].params["yaw_offset_range"] = (-0.3, 0.3)

  ### CURRICULUM

  # Terrain: the rough sub-terrains are reused with lower proportions, the rest
  # goes to stairs.
  assert cfg.scene.terrain is not None
  terrain_generator = cfg.scene.terrain.terrain_generator
  assert terrain_generator is not None
  rough = terrain_generator.sub_terrains

  # Stairs, risers up to 20 cm, three tread widths, both directions.
  stairs_down = replace(rough["stairs_down"], step_height_range=(0.02, 0.2))
  stairs_up = replace(rough["stairs_up"], step_height_range=(0.02, 0.2))

  terrain_generator.sub_terrains = {
    "flat": replace(rough["flat"], proportion=0.03),
    "pebbles": replace(rough["pebbles"], proportion=0.05),
    "random_boxes": replace(rough["random_boxes"], proportion=0.08),
    "random_grid_fine": replace(rough["random_grid_fine"], proportion=0.05),
    "random_grid_coarse": replace(rough["random_grid_coarse"], proportion=0.05),
    "hf_discrete_obstacles": replace(rough["hf_discrete_obstacles"], proportion=0.05),
    "perlin_noise": replace(rough["perlin_noise"], proportion=0.05),
    "stairs_down_narrow": replace(stairs_down, proportion=0.06, step_width=0.28),
    "stairs_up_narrow": replace(stairs_up, proportion=0.06, step_width=0.28),
    "stairs_down": replace(stairs_down, proportion=0.07, step_width=0.35),
    "stairs_up": replace(stairs_up, proportion=0.07, step_width=0.35),
    "stairs_down_wide": replace(stairs_down, proportion=0.06, step_width=0.45),
    "stairs_up_wide": replace(stairs_up, proportion=0.06, step_width=0.45),
    # Irregular stairs: each riser sampled from the range, scaled by (0.5 + 0.5 * difficulty).
    "random_stairs": terrain_gen.BoxRandomStairsTerrainCfg(
      proportion=0.07,
      step_height_range=(0.04, 0.2),
      step_width=0.35,
      platform_width=0.6,
      border_width=0.1,
    ),
    # Open-riser stairs (thin slabs), tread narrows from 0.45 to 0.30 with difficulty.
    "open_stairs_up": terrain_gen.BoxOpenStairsTerrainCfg(
      proportion=0.05,
      step_height_range=(0.02, 0.2),
      step_width_range=(0.3, 0.45),
      platform_width=0.6,
      border_width=0.1,
      inverted=True,
    ),
    # Straight limited-width staircases with open sides (real stairs without
    # railings): falling off the sides teaches caution and some fall recovery.
    "straight_stairs_down": BoxStraightStairsTerrainCfg(
      proportion=0.04,
      step_height_range=(0.02, 0.2),
      spawn="top",
    ),
    "straight_stairs_up": BoxStraightStairsTerrainCfg(
      proportion=0.10,
      step_height_range=(0.02, 0.2),
      spawn="bottom",
    ),
  }

  return cfg


def pal_kangaroo_hands_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with hands (5 DoF per arms) rough terrain velocity configuration."""
  cfg = pal_kangaroo_baseline_env_cfg(play=play)

  cfg.scene.entities = {"robot": get_kangaroo_hands_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_HANDS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_HANDS_ACTUATOR_NAMES

  return cfg


def pal_kangaroo_grippers_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with grippers (7 DoF per arms) rough terrain velocity configuration."""
  cfg = pal_kangaroo_baseline_env_cfg(play=play)

  cfg.scene.entities = {"robot": get_kangaroo_grippers_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_GRIPPERS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_GRIPPERS_ACTUATOR_NAMES

  return cfg


def pal_kangaroo_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO flat terrain velocity configuration."""
  cfg = pal_kangaroo_baseline_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Disable terrain curriculum.
  assert cfg.curriculum is not None
  assert "terrain_levels" in cfg.curriculum
  del cfg.curriculum["terrain_levels"]

  if play:
    # Disable command curriculum.
    assert "command_vel" in cfg.curriculum
    del cfg.curriculum["command_vel"]

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.5, 2.0)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg


def pal_kangaroo_lower_body_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with lower_body (Legs + Pelvis) flat terrain velocity configuration."""
  cfg = pal_kangaroo_flat_env_cfg(play=play)

  for pose_type in ("std_walking", "std_running"):
    del cfg.rewards["pose"].params[pose_type][r"arm_.*_1_.*"]
    del cfg.rewards["pose"].params[pose_type][r"arm_.*_4_.*"]
    del cfg.rewards["pose"].params[pose_type][r"arm_.*_(?![14]_joint)\d+_joint"]

  cfg.scene.entities = {"robot": get_kangaroo_lower_body_robot_cfg()}

  cfg.rewards["action_rate_l2"].weight = -0.2
  cfg.rewards["upright"].weight = 1.5

  # Adjust noise parameters for the lower body kangaroo
  # These parameters worked for the microstrain IMU
  cfg.observations["actor"].terms["imu_projected_gravity"].noise = Unoise(
    n_min=-0.025, n_max=0.025
  )
  # Maintain base linear acceleration for the kangaroo lower body policies
  # TODO: Train and test a policy without the base linear acceleration term
  cfg.observations["actor"].terms["base_lin_acc"] = ObservationTermCfg(
    func=mdp.builtin_sensor,
    params={"sensor_name": "robot/imu_lin_acc"},
    noise=Unoise(n_min=-1.0, n_max=1.0),
  )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_LOWER_BODY_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_LOWER_BODY_ACTUATOR_NAMES

  return cfg


def pal_kangaroo_hands_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with hands (5 DoF per arms) flat terrain velocity configuration."""
  cfg = pal_kangaroo_flat_env_cfg(play=play)

  cfg.scene.entities = {"robot": get_kangaroo_hands_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_HANDS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_HANDS_ACTUATOR_NAMES

  return cfg


def pal_kangaroo_grippers_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Robotics KANGAROO with grippers (7 DoF per arms) flat terrain velocity configuration."""
  cfg = pal_kangaroo_flat_env_cfg(play=play)

  cfg.scene.entities = {"robot": get_kangaroo_grippers_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = KANGAROO_GRIPPERS_ACTION_SCALE
  joint_pos_action.actuator_names = KANGAROO_GRIPPERS_ACTUATOR_NAMES

  return cfg
