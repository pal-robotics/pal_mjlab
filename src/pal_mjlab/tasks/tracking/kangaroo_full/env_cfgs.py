"""PAL Kangaroo full-model flat environment configurations.

The action is in actuator space: the position targets of the screws, of the arms
and of the two actuators of the waist, which move its joints through a differential.
The joint state observed is in joint space, the joints of the simple model, which
the transmissions of the legs give from the simulated screws and linkage joints.
"""

from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from pal_mjlab.robots import (
  KANGAROO_FULL_ACTION_SCALE,
  KANGAROO_FULL_ACTUATED_JOINT_NAMES,
  KANGAROO_FULL_WAIST_ACTUATOR_HOME_POS,
  get_kangaroo_full_robot_cfg,
)
from pal_mjlab.robots.pal_kangaroo_full.kangaroo_full_entity import (
  ARM_DOF,
  KangarooFullEntity,
)
from pal_mjlab.tasks.tracking.kangaroo.env_cfgs import (
  pal_kangaroo_flat_tracking_env_cfg,
  pal_kangaroo_grippers_flat_tracking_env_cfg,
)


class KangarooFullAction(BaseAction):
  """Position targets of the full model's actuators: those of the waist, which are
  lengths of its tendons, then those of the arms and of the screws, which are
  positions of their joints.

  One term for both, as there is one action: its targets are the tendons then the
  joints, and its offset is their positions in the initial state.

  With ``target_ramp`` the actuators track a reference that moves in a straight
  line from where it is to each target, and reaches it in the physics steps of a
  policy step, as pal_policy_controller's target_ramp gives the drives. It starts
  where the actuators are, at first and after a reset.
  """

  cfg: "KangarooFullActionCfg"

  def __init__(self, cfg: "KangarooFullActionCfg", env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._tendon_ids = self._target_ids[: self._num_tendons]
    self._joint_ids = self._target_ids[self._num_tendons :]
    waist = [cfg.waist_offset[name] for name in self._target_names[: self._num_tendons]]
    self._offset = torch.cat(
      [
        torch.tensor(waist, device=self.device).repeat(self.num_envs, 1),
        self._entity.data.default_joint_pos[:, self._joint_ids].clone(),
      ],
      dim=1,
    )
    self._reference = torch.zeros_like(self._processed_actions)
    self._ramp_steps_left = 0
    # The envs whose reference starts where their actuators are.
    self._restart = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    if not self.cfg.target_ramp:
      return
    # A reset has moved the robot by now, which it had not when it reset this term.
    self._reference = self._ramp_start()
    self._restart[:] = False
    self._ramp_steps_left = self._env.cfg.decimation

  def _ramp_start(self) -> torch.Tensor:
    """Where the ramp to the next targets starts: the reference, or where the
    actuators are in the envs that reset."""
    data = self._entity.data
    position = torch.cat(
      [data.tendon_len[:, self._tendon_ids], data.joint_pos[:, self._joint_ids]],
      dim=1,
    )
    return torch.where(self._restart[:, None], position, self._reference)

  @property
  def target_ramp(self) -> bool:
    """Whether the actuators get a ramp to each target."""
    return self.cfg.target_ramp

  @property
  def ramp_start_action(self) -> torch.Tensor:
    """The action whose targets are where the ramp to the next targets starts: the
    last action but after a reset. What the next step depends on besides the action."""
    return (self._ramp_start() - self._offset) / self._scale

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._restart[slice(None) if env_ids is None else env_ids] = True

  def _find_targets(self, cfg: BaseActionCfg) -> tuple[list[int], list[str]]:
    """The tendons of the waist among the entity's tendons, then the joints with
    an actuator among its joints."""
    assert isinstance(cfg, KangarooFullActionCfg)
    tendon_ids, tendon_names = self._entity.find_tendons(
      tuple(cfg.waist_offset), preserve_order=True
    )
    joint_ids, joint_names = self._entity.find_joints_by_actuator_names(
      cfg.actuator_names
    )
    self._num_tendons = len(tendon_ids)
    return tendon_ids + joint_ids, tendon_names + joint_names

  def apply_actions(self) -> None:
    targets = self._processed_actions
    if self.cfg.target_ramp:
      if self._ramp_steps_left > 0:
        self._reference = (
          self._reference + (targets - self._reference) / self._ramp_steps_left
        )
        self._ramp_steps_left -= 1
      targets = self._reference
    waist, joints = targets.split((self._num_tendons, len(self._joint_ids)), dim=1)
    self._entity.set_tendon_len_target(waist, tendon_ids=self._tendon_ids)
    self._entity.set_joint_position_target(joints, joint_ids=self._joint_ids)


@dataclass(kw_only=True)
class KangarooFullActionCfg(BaseActionCfg):
  waist_offset: dict[str, float]
  """The offset of the action of each actuator of the waist, by its tendon."""
  target_ramp: bool = False
  """Ramp the actuators' targets as pal_policy_controller's target_ramp does."""

  def build(self, env: ManagerBasedRlEnv) -> KangarooFullAction:
    return KangarooFullAction(self, env)


def joint_pos_rel(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint space positions, relative to those of the initial state."""
  robot = env.scene["robot"]
  assert isinstance(robot, KangarooFullEntity)
  return robot.joint_space_state()[0] - robot.default_joint_space_pos


def joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint space velocities."""
  robot = env.scene["robot"]
  assert isinstance(robot, KangarooFullEntity)
  return robot.joint_space_state()[1]


def _use_full_model(cfg: ManagerBasedRlEnvCfg) -> None:
  """Put the full model in a configuration made for the simple one."""
  cfg.scene.entities = {"robot": get_kangaroo_full_robot_cfg()}

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  assert joint_pos_action.use_default_offset
  cfg.actions["joint_pos"] = KangarooFullActionCfg(
    entity_name=joint_pos_action.entity_name,
    # Every actuator of the full model: those the simple model's action names
    # are on its own joints.
    actuator_names=(".*",),
    scale=KANGAROO_FULL_ACTION_SCALE,
    waist_offset=KANGAROO_FULL_WAIST_ACTUATOR_HOME_POS,
    clip=joint_pos_action.clip,
    target_ramp=getattr(joint_pos_action, "target_ramp", False),
  )

  for group in (cfg.observations["actor"], cfg.observations["critic"]):
    group.terms["joint_pos"].func, group.terms["joint_pos"].params = joint_pos_rel, {}
    group.terms["joint_vel"].func, group.terms["joint_vel"].params = joint_vel, {}
  # The limits are those of the actuated joints: the screws, the arms and the waist.
  cfg.rewards["joint_limit"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=KANGAROO_FULL_ACTUATED_JOINT_NAMES
  )
  # The hulls bound the hip and ankle joints of the simple model, to keep it where
  # the screws reach. The full model has the screws, with limits of their own, and
  # no hip joints.
  cfg.rewards.pop("convex_hull_joint_limits_hip", None)
  cfg.rewards.pop("convex_hull_joint_limits_ankle", None)
  # No encoder bias: the full model reads its joints, and commands its actuators,
  # without one.
  del cfg.events["encoder_bias"]

  # The loops of the legs open at the simple model's 5 ms timestep.
  cfg.sim.mujoco.timestep = 0.002
  cfg.decimation = 10
  # With the simple model's 10 and 20 the solver and its line search stop short of
  # their tolerances in some steps; these cost no time.
  cfg.sim.mujoco.iterations = 20
  cfg.sim.mujoco.ls_iterations = 50
  # Each leg's loops alone take 36 constraint rows.
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 500


def pal_kangaroo_full_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create PAL Kangaroo full-model flat terrain configuration, without a motion.

  The robot stands on the ground and the action moves the position targets of its
  screws, arms and waist around the home pose. There is no task to learn.
  """
  cfg = make_tracking_env_cfg()

  # No motion: neither its command nor the terms that read it.
  cfg.commands = {}
  motion_terms = (
    "command",
    "motion_anchor_pos_b",
    "motion_anchor_ori_b",
    "body_pos",
    "body_ori",
  )
  for group in (cfg.observations["actor"], cfg.observations["critic"]):
    for name in motion_terms:
      group.terms.pop(name, None)
  # The IMU's linear acceleration is critic-only, as in every Kangaroo task.
  cfg.observations["critic"].terms["base_lin_acc"] = ObservationTermCfg(
    func=mdp.builtin_sensor,
    params={"sensor_name": "robot/imu_lin_acc"},
  )
  cfg.rewards = {name: cfg.rewards[name] for name in ("action_rate_l2", "joint_limit")}
  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": 1.0}
    ),
  }
  # The motion command reset the robot; without it, a reset is to the home pose.
  cfg.events["reset_to_home"] = EventTermCfg(
    func=mdp.reset_scene_to_default, mode="reset"
  )
  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_foot(0|2|4|6|8|10)_collision$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("pelvis_2_link",)
  cfg.viewer.body_name = "pelvis_2_link"

  _use_full_model(cfg)

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

  return cfg


# The tracking configuration of the simple model with the arms of the full one.
_simple_tracking_env_cfg = (
  pal_kangaroo_flat_tracking_env_cfg
  if ARM_DOF == 4
  else pal_kangaroo_grippers_flat_tracking_env_cfg
)


def pal_kangaroo_full_flat_tracking_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create PAL Kangaroo full-model flat terrain tracking configuration.

  The configuration of the simple model with the same arms, the grippers one but
  with ``ARM_DOF`` 4, with its tracked bodies, rewards and terminations, on the
  full model.

  Its motions are in joint space, the joints of the simple model, and so are the
  bodies it tracks. It needs a motion command that reads the robot there, through
  ``KangarooFullEntity``: mjlab's reads the simulated joints and bodies, which in
  the legs are others. SuperMimic puts its own in, so this configuration is not
  registered as a task.
  """
  cfg = _simple_tracking_env_cfg(play=play)

  _use_full_model(cfg)
  # A world whose physics diverged starts over, before its state reaches a learner.
  cfg.terminations["nan"] = TerminationTermCfg(func=mdp.nan_detection)

  return cfg
