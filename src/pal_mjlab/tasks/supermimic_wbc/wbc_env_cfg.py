"""WBC motion tracking trained with SuperMimic: robot-agnostic base configuration.

The WBC task (``tasks/WBC``), rebuilt for SuperMimic. Robot configs
(``kangaroo/env_cfgs.py``) fill in the robot, its bodies, joints, sensors and
randomization targets. Same as the WBC task:
  - the motion command: CSV clips retargeted on the fly, the adaptive failure sampler,
    reset noise (``WbcMotionCommand``, ``mdp/commands.py``);
  - the actor's command (the goal) and proprioception, with the WBC noise;
  - the rewards' formulas and weights; the terminations; the domain randomization.
What SuperMimic needs changes:
  - every observation, reward and failure is a single definition (``@imaginable``), so
    imagination computes them as the env does;
  - an episode ends at its clip's end (``motion_end``): no teleport to a new clip;
  - the goal is noise-free (imagination encodes it once per step);
  - reward kernels sized for a gradient method (see the rewards below), with a fine
    body-position kernel so a single body far off (a hand) still costs;
  - gentler starts early in training: the reset noise ramps from half to its full range
    (``reset_noise`` curriculum);
  - no pushes (the world model cannot foresee them);
  - ``self_collisions`` from the collision capsules' FK instead of a contact sensor (a
    predicted state has no contacts); the grippers' finger meshes are left out;
  - no ``angular_momentum`` or ``survival``; no reward curriculum (imagination reads fixed
    weights);
  - the critic sees the heading state, the goal, the sim context ξ, the root-pose error
    and the time left.
"""

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from pal_mjlab.rl.supermimic.names import ImaginationCfg, SuperMimicEnvCfg
from pal_mjlab.tasks.supermimic_wbc import mdp

VELOCITY_RANGE = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.2, 0.2),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}
"""Root velocity noise at reset (world frame)."""

UPPER_BODY_JOINT_NAMES: tuple[str, ...] = (r"^(?!.*leg).*$",)
"""The joints in the goal: every joint whose name does not contain "leg". The legs'
motion follows from the base references, and they are hard to command at deployment."""

FAILURE_TERMS = ("anchor_pos", "anchor_ori", "ee_body_pos")


def make_wbc_env_cfg() -> SuperMimicEnvCfg:
  """Create the base SuperMimic WBC configuration."""

  ##
  # Observations
  ##

  goal_terms = {
    "ref_base_height": ObservationTermCfg(func=mdp.ref_base_height),
    "ref_base_lin_vel_b": ObservationTermCfg(func=mdp.ref_base_lin_vel_b),
    "ref_base_ang_vel_b": ObservationTermCfg(func=mdp.ref_base_ang_vel_b),
    "ref_gravity_b": ObservationTermCfg(func=mdp.ref_gravity_b),
    "ref_joint_pos": ObservationTermCfg(
      func=mdp.ref_joint_pos,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_JOINT_NAMES)},
    ),
    "ref_joint_vel": ObservationTermCfg(
      func=mdp.ref_joint_vel,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_JOINT_NAMES)},
    ),
    "ref_cop_vs_com": ObservationTermCfg(func=mdp.ref_cop_vs_com),
  }

  # The IMU terms are the IMU site's FK (a predicted state has no sensors). Joint
  # selections and the IMU site are set per robot.
  proprio_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.site_ang_vel,
      params={"site": ""},
      noise=Unoise(n_min=-0.1, n_max=0.1),
    ),
    "imu_projected_gravity": ObservationTermCfg(
      func=mdp.site_projected_gravity,
      params={"site": "", "biased": True},  # Through the IMU's mounting error (ξ).
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"biased": True},
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.3, n_max=0.3)
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  critic_terms = {
    "heading_state": ObservationTermCfg(func=mdp.heading_state),
    **goal_terms,
    "sim_context": ObservationTermCfg(func=mdp.context),
    "root_pose_error": ObservationTermCfg(func=mdp.motion_root_pose_error),
    "time_left": ObservationTermCfg(func=mdp.motion_time_left),
  }

  observations = {
    "goal": ObservationGroupCfg(
      terms=goal_terms, concatenate_terms=True, enable_corruption=False
    ),
    # One frame (SuperMimic needs the history length set).
    "proprio": ObservationGroupCfg(
      terms=proprio_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=1,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False
    ),
  }

  ##
  # Actions (scale set per robot)
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.5,
      use_default_offset=True,
    )
  }

  ##
  # Commands
  ##

  commands: dict[str, CommandTermCfg] = {
    "motion": mdp.WbcMotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=True,
      pose_range={
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.05),
        "z": (-0.01, 0.01),
        "roll": (-0.1, 0.1),
        "pitch": (-0.1, 0.1),
        "yaw": (-0.2, 0.2),
      },
      velocity_range=VELOCITY_RANGE,
      joint_position_range=(-0.1, 0.1),
      # Set per robot; motion_dir on the command line (--env.commands.motion.motion-dir).
      motion_dir="",
      anchor_body_name="",
      body_names=(),
      cop_body_names=(),
      robot_type="",
      input_fps=30.0,
      output_fps=None,
      max_frames=3_000_000,
      precision="float16",
    )
  }

  ##
  # Events: the sim context ξ (randomization targets set per robot)
  ##

  events: dict[str, EventTermCfg] = {
    "base_com": EventTermCfg(
      mode="startup",
      func=mdp.dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=mdp.dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)},
    ),
    # The IMU mounted off by a constant roll and pitch (~1 deg each): per-step gravity
    # noise averages out and does not teach it; the velocity policy, sim-stable, drifted
    # into a slow lean on the robot. In ξ (``imu_tilt``), so imagination applies it too.
    # Well below the pitch encoders' bias (set per robot): with a single frame of input the
    # policy cannot tell which sensor is off, and must learn to trust gravity over the legs.
    "imu_tilt_bias": EventTermCfg(
      mode="startup",
      func=mdp.imu_tilt_bias,
      params={"angle_range": (-0.02, 0.02)},
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),
        "operation": "abs",
        "ranges": (0.3, 1.2),
        "shared_random": True,  # All foot geoms share the same friction.
      },
    ),
    # The drives deliver less (or more) than the model's PD gains and torque limits. Mostly
    # all the legs together, and rather less: with every leg gain at half, a policy trained
    # on +-20% per joint stands, then leans and steps forward once the arms reach ahead, as
    # on the robot. Total gain factors: 0.54 to 1.32.
    "actuator_strength": EventTermCfg(
      mode="startup",
      func=mdp.actuator_strength,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=()),
        "shared_gain_range": (0.6, 1.2),
        "kp_range": (0.9, 1.1),
        "kd_range": (0.9, 1.1),
        "effort_range": (0.8, 1.2),
      },
    ),
  }

  ##
  # Rewards. exp(-e / std²) is flat far from its target, where the policy gets no gradient;
  # its slope peaks at an error of std / √2, so each std is about the error the policy
  # must still correct. Near the target the pull is ~ e / std², so a loose kernel barely
  # corrects small errors: the wide kernels (body_pos, std 0.3) give the gradient from far
  # off, the tight ones (body_pos_fine, the velocities) the precision, close to PPO WBC's.
  ##

  rewards: dict[str, RewardTermCfg] = {
    "motion_global_root_pos": RewardTermCfg(
      func=mdp.motion_global_root_pos_exp, weight=0.5, params={"std": 0.5}
    ),
    "motion_global_root_ori": RewardTermCfg(
      func=mdp.motion_global_root_ori_exp, weight=1.0, params={"std": 0.4}
    ),
    "motion_body_pos": RewardTermCfg(
      func=mdp.motion_body_pos_exp, weight=1.5, params={"std": 0.3}
    ),
    # A narrow kernel next to the wide one: the wide one averages the bodies and barely
    # notices one far off (a hand 0.25 m off, the others at 5 cm: 0.88), yet that hand ends
    # the episode (ee_body_pos); this one gives 0.33 there, and keeps pulling at a few cm.
    "motion_body_pos_fine": RewardTermCfg(
      func=mdp.motion_body_pos_exp, weight=1.0, params={"std": 0.1}
    ),
    "motion_body_ori": RewardTermCfg(
      func=mdp.motion_body_ori_exp, weight=1.0, params={"std": 0.4}
    ),
    "motion_body_lin_vel": RewardTermCfg(
      func=mdp.motion_body_lin_vel_exp, weight=1.0, params={"std": 0.5}
    ),
    "motion_body_ang_vel": RewardTermCfg(
      func=mdp.motion_body_ang_vel_exp, weight=1.0, params={"std": 1.2}
    ),
    "motion_root_lin_vel_b": RewardTermCfg(
      func=mdp.motion_root_lin_vel_b_exp, weight=1.0, params={"std": 0.2}
    ),
    "motion_root_ang_vel_b": RewardTermCfg(
      func=mdp.motion_root_ang_vel_b_exp, weight=1.0, params={"std": 0.4}
    ),
    # Means of per-joint kernels (``mdp/rewards.py``), each joint's std by name (set per
    # robot): one std here would mix the leg length joints (m) with the hinges (rad).
    "motion_joint_pos": RewardTermCfg(
      func=mdp.motion_joint_pos_exp,
      weight=1.0,
      params={"std": 0.2, "asset_cfg": SceneEntityCfg("robot")},  # Set per robot.
    ),
    # Pulls a joint back from far off, where its kernel is flat.
    "motion_joint_pos_l2": RewardTermCfg(
      func=mdp.motion_joint_pos_l2,
      weight=-0.1,
      params={"std": 0.2, "asset_cfg": SceneEntityCfg("robot")},  # Set per robot.
    ),
    "motion_joint_vel": RewardTermCfg(
      func=mdp.motion_joint_vel_exp,
      weight=0.5,
      params={"std": 1.5, "asset_cfg": SceneEntityCfg("robot")},  # Set per robot.
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.15),
    # Geometric (``mdp/self_collision.py``): the FK bodies must hold every collision
    # capsule's body (set per robot).
    "self_collisions": RewardTermCfg(func=mdp.self_collision_cost, weight=-10.0),
    "joint_limit": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": SceneEntityCfg("robot")},  # Set per robot.
    ),
  }

  ##
  # Terminations
  ##

  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    # A time out: the adaptive sampler counts failures only.
    "motion_end": TerminationTermCfg(
      func=mdp.motion_end, params={"command_name": "motion"}, time_out=True
    ),
    "anchor_pos": TerminationTermCfg(
      func=mdp.bad_anchor_height, params={"threshold": 0.25}
    ),
    "anchor_ori": TerminationTermCfg(func=mdp.bad_anchor_ori, params={"threshold": 0.8}),
    "ee_body_pos": TerminationTermCfg(
      func=mdp.bad_body_height,
      params={"threshold": 0.25, "body_names": ()},  # Set per robot.
    ),
  }

  ##
  # Curriculum
  ##

  # 50k env steps: 20k SuperMimic iterations (2.5 env steps each).
  curriculum: dict[str, CurriculumTermCfg] = {
    "reset_noise": CurriculumTermCfg(
      func=mdp.reset_noise_ramp,
      params={"command_name": "motion", "start_scale": 0.5, "ramp_steps": 2_000},
    ),
  }

  ##
  # SuperMimic: what it reads from the env (bodies, sites, ξ set per robot)
  ##

  imagination = ImaginationCfg(
    command="motion",
    failure_terms=FAILURE_TERMS,
    goal_group="goal",
    proprio_group="proprio",
    action_term="joint_pos",
    context=ObservationTermCfg(
      func=mdp.wbc_context,
      params={
        "friction_asset_cfg": SceneEntityCfg("robot", geom_names=()),
        "bias_asset_cfg": SceneEntityCfg("robot"),
        "com_asset_cfg": SceneEntityCfg("robot", body_names=()),
        "dof_asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "body_friction_asset_cfg": SceneEntityCfg("robot", geom_names=()),
        "strength_asset_cfg": SceneEntityCfg("robot", joint_names=()),
      },
    ),
  )

  return SuperMimicEnvCfg(
    imagination=imagination,
    scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=1),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per robot.
      distance=2.8,
      fovy=55.0,
      elevation=-5.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      nconmax=100,
      njmax=300,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=10.0,
    # The SuperMimic runner stores terminal states, then resets the done envs itself.
    auto_reset=False,
  )
