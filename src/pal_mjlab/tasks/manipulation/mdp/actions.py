"""Actions that move the upper body of a robot that a whole-body controller balances, and
its grippers."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import GRIPPER_STROKE
from pal_mjlab.tasks.manipulation.mdp.controller import WholeBodyController
from pal_mjlab.tasks.tracking.mdp.actions import RampedJointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_UPPER_BODY_HEAD = (
  "base_projected_gravity",
  "base_ang_vel",
  "joint_pos",
  "joint_vel",
  "actions",
  "motion_goal",
  "velocity_command",
  "base_height_command",
)
"""What supermimic's upper-body heads observe, in this order."""


class ResumableAction(ActionTerm):
  """An action that can go on from a stored state, also in another environment.

  mjlab resets the actions after the reset events. So what an event restores waits here
  until the action's own reset, which takes it instead of starting afresh.
  """

  def __init__(self, cfg: ActionTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self._restored: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []

  def state(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """What the action remembers from step to step, (len(env_ids), ...) each."""
    return {name: values[env_ids] for name, values in self._memory().items()}

  def restore(self, env_ids: torch.Tensor, state: dict[str, torch.Tensor]) -> None:
    """Let the next reset of these environments go on from here."""
    self._restored.append((env_ids, state))

  def _take_restored(self) -> None:
    memory = self._memory()
    for env_ids, state in self._restored:
      for name, values in memory.items():
        values[env_ids] = state[name]
    self._restored.clear()

  command_kind: ClassVar[Literal["speed", "position"]]
  """Whether a command says how fast its target is to move, or where it is to go."""
  max_step: torch.Tensor
  """How far a target moves in one step at most, (action_dim,), in rad and m."""

  @property
  @abstractmethod
  def command_names(self) -> tuple[str, ...]:
    """What each number of the action moves."""

  @property
  @abstractmethod
  def command_range(self) -> tuple[torch.Tensor, torch.Tensor]:
    """What the commands -1 and 1 stand for, (action_dim,) each, in rad, m and s."""

  @abstractmethod
  def hold_still(self) -> torch.Tensor:
    """The action that leaves every target where it is, (num_envs, action_dim)."""

  @abstractmethod
  def _memory(self) -> dict[str, torch.Tensor]:
    """The tensors themselves, (num_envs, ...) each."""


@dataclass(kw_only=True)
class UpperBodyActionCfg(ActionTermCfg):
  """The action moves the targets of the waist's and the arms' joints and of the base's
  height, each from -1 to 1 of its greatest speed. With zeros the robot stands still.

  The controller finds the legs. It keeps the feet where they are: it does not walk.
  """

  entity_name: str = "robot"
  controller: str = "wbc_v2009"
  """An upper-body head of supermimic: its name in pal_kangaroo_policies, or its folder."""
  held_joints: tuple[str, ...] = ("pelvis_1_joint",)
  """Joints that stay as they are at a reset. The waist's roll is zero in all of the
  controllers' motions, and moving it makes the robot fall."""
  joint_speed: float = 2.0
  """rad/s. This and the next two are the greatest in the controller's own motions."""
  height_speed: float = 0.15
  """m/s."""
  heights: tuple[float, float] = (0.61, 0.95)
  """Metres from the ground to the base."""
  stand_height: float = 0.906
  """Metres. The target after a reset, when the joints' are where the joints are."""

  def build(self, env: ManagerBasedRlEnv) -> UpperBodyAction:
    return UpperBodyAction(self, env)


class UpperBodyAction(ResumableAction):
  cfg: UpperBodyActionCfg
  command_kind = "speed"

  def __init__(self, cfg: UpperBodyActionCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.controller = WholeBodyController(cfg.controller).to(self.device)
    self._check_robot()
    names = self.controller.joint_names
    self._joints = RampedJointPositionActionCfg(
      entity_name=cfg.entity_name,
      actuator_names=names,
      preserve_order=True,
      scale=self.controller.action_scale,
      offset=self.controller.action_offset,
      use_default_offset=False,
      target_ramp=self.controller.target_ramp,
    ).build(env)
    default = self.controller.default_joint_pos
    self._default = torch.tensor([default[name] for name in names], device=self.device)

    goal = self.controller.goal_joint_names
    self.joint_names = tuple(name for name in goal if name not in cfg.held_joints)
    """The joints that the action moves, in its order. The base's height is the last."""
    self._upper = self._entity.find_joints(self.joint_names, preserve_order=True)[0]
    self._goal_joints = self._entity.find_joints(goal, preserve_order=True)[0]
    self._moved = [goal.index(name) for name in self.joint_names]
    self._at_reset = torch.zeros((self.num_envs, len(goal)), device=self.device)
    count = len(self.joint_names)
    speeds = [cfg.joint_speed] * count + [cfg.height_speed]
    self.max_step = torch.tensor(speeds, device=self.device) * env.step_dt
    self.target = torch.zeros((self.num_envs, count + 1), device=self.device)
    """Where the joints and the base's height are to be, (num_envs, action_dim)."""
    joints = self._entity.data.soft_joint_pos_limits[:, self._upper]
    height = torch.tensor(cfg.heights, device=self.device).expand(self.num_envs, 1, 2)
    self._limits = torch.cat([joints, height], 1)
    self._raw_action = torch.zeros_like(self.target)
    self._facing = torch.zeros((self.num_envs, 2, 3), device=self.device)

  @property
  def action_dim(self) -> int:
    return len(self.joint_names) + 1

  @property
  def command_names(self) -> tuple[str, ...]:
    return (*self.joint_names, "base_height")

  @property
  def command_range(self) -> tuple[torch.Tensor, torch.Tensor]:
    speeds = self.max_step / self._env.step_dt
    return -speeds, speeds

  def hold_still(self) -> torch.Tensor:
    return torch.zeros_like(self.target)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_action

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._joints.reset(env_ids)
    self._raw_action[ids] = 0.0
    self._start(ids)
    self._take_restored()

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_action[:] = actions
    # A target that starts beyond a limit may stay there or come back.
    low = torch.minimum(self._limits[..., 0], self.target)
    high = torch.maximum(self._limits[..., 1], self.target)
    moved = self.target + actions.clamp(-1, 1) * self.max_step
    moved = torch.clamp(moved, low, high)
    observation = self.observe((moved - self.target) / self._env.step_dt)
    self.target = moved
    self._joints.process_actions(self.controller(observation))

  def apply_actions(self) -> None:
    self._joints.apply_actions()

  def observe(self, velocity: torch.Tensor) -> torch.Tensor:
    """What the controller is told when the targets are to move at `velocity`."""
    data, ids = self._entity.data, self._joints.target_ids
    position, speed = self._at_reset.clone(), torch.zeros_like(self._at_reset)
    position[:, self._moved] = self.target[:, :-1]
    speed[:, self._moved] = velocity[:, :-1]
    ahead = [
      position + frame * self.controller.goal_dt * speed
      for frame in range(self.controller.goal_frames)
    ]
    # The first two columns of the rotation to where it is to face, seen from the base.
    rotation = [
      quat_apply_inverse(data.root_link_quat_w, axis) for axis in self._facing.unbind(1)
    ]
    goal = [part for joints in ahead for part in (joints, speed, *rotation)]
    return torch.cat(
      [
        data.projected_gravity_b,
        data.root_link_ang_vel_b,
        data.joint_pos_biased[:, ids] - self._default,
        data.joint_vel[:, ids],
        self._joints.raw_action,
        *goal,
        torch.zeros((self.num_envs, 3), device=self.device),  # it does not walk
        self.target[:, -1:],
      ],
      1,
    )

  def _memory(self) -> dict[str, torch.Tensor]:
    return {
      "target": self.target,
      "facing": self._facing,
      "at_reset": self._at_reset,
      # The controller observes its own last action, and its targets ramp from where
      # they were.
      "controller_action": self._joints.raw_action,
      "ramp_from": self._joints._reference,
      "ramp_starts_at_joints": self._joints._restart,
    }

  def _start(self, ids: torch.Tensor | slice) -> None:
    """Hold the pose and the heading that the robot has."""
    data = self._entity.data
    self._at_reset[ids] = data.joint_pos[ids][:, self._goal_joints]
    self.target[ids, :-1] = self._at_reset[ids][:, self._moved]
    self.target[ids, -1] = self.cfg.stand_height
    # Not `root_link_quat_w`, which at a reset is still that of before.
    heading = yaw_quat(data.data.qpos[ids][:, data.indexing.free_joint_q_adr[3:7]])
    for number, axis in enumerate(torch.eye(3, device=self.device)[:2]):
      self._facing[ids, number] = quat_apply(heading, axis.expand(len(heading), 3))

  def _check_robot(self) -> None:
    controller, name = self.controller, self.controller.name
    if controller.observation_names != _UPPER_BODY_HEAD:
      raise ValueError(
        f"{name} is not an upper-body head: it observes "
        f"{', '.join(controller.observation_names)}, and those observe "
        f"{', '.join(_UPPER_BODY_HEAD)}"
      )
    step = self._env.step_dt
    if abs(step - controller.control_dt) > 1e-6:
      raise ValueError(
        f"{name} acts every {controller.control_dt} s, not every {step} s"
      )
    gains = {
      joint: (actuator.cfg.stiffness, actuator.cfg.damping)
      for actuator in self._entity.actuators
      for joint in actuator.target_names
    }
    for joint in controller.joint_names:
      wanted = (controller.stiffness[joint], controller.damping[joint])
      if joint not in gains or not torch.allclose(
        torch.tensor(gains[joint]), torch.tensor(wanted), rtol=1e-3
      ):
        raise ValueError(
          f"{name} needs {joint} with stiffness and damping {wanted}, "
          f"but the robot has {gains.get(joint)}"
        )


@dataclass(kw_only=True)
class GripperActionCfg(ActionTermCfg):
  """The action names the opening that is wanted of the left and the right gripper, from
  -1, closed, to 1, open. Their targets go there at a limited speed. They start open.

  With a speed as the command, closing on a box took ten steps in the same direction. A
  policy that tries things at random hardly ever does that.
  """

  entity_name: str = "robot"
  speed: float = 0.14
  """m/s. From open to closed in half a second."""

  def build(self, env: ManagerBasedRlEnv) -> GripperAction:
    return GripperAction(self, env)


class GripperAction(ResumableAction):
  cfg: GripperActionCfg
  command_kind = "position"
  joint_names = ("gripper_left_finger_joint", "gripper_right_finger_joint")

  def __init__(self, cfg: GripperActionCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self._fingers = self._entity.find_joints(self.joint_names, preserve_order=True)[0]
    self.max_step = torch.full((2,), cfg.speed * env.step_dt, device=self.device)
    self.target = torch.full((self.num_envs, 2), GRIPPER_STROKE, device=self.device)
    """How far the grippers are to be open, in m."""
    self._raw_action = torch.zeros_like(self.target)

  @property
  def action_dim(self) -> int:
    return len(self.joint_names)

  @property
  def command_names(self) -> tuple[str, ...]:
    return self.joint_names

  @property
  def command_range(self) -> tuple[torch.Tensor, torch.Tensor]:
    closed = torch.zeros(2, device=self.device)
    return closed, closed + GRIPPER_STROKE

  def hold_still(self) -> torch.Tensor:
    return 2 * self.target / GRIPPER_STROKE - 1

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_action

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._raw_action[ids] = 0.0
    self.target[ids] = GRIPPER_STROKE
    self._take_restored()

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_action[:] = actions
    wanted = (actions.clamp(-1, 1) + 1) / 2 * GRIPPER_STROKE
    self.target += (wanted - self.target).clamp(-self.max_step, self.max_step)

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(self.target, joint_ids=self._fingers)

  def _memory(self) -> dict[str, torch.Tensor]:
    return {"target": self.target}


def hold_still(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The action that leaves the targets of all `ResumableAction`s where they are."""
  terms = [env.action_manager.get_term(n) for n in env.action_manager.active_terms]
  assert all(isinstance(term, ResumableAction) for term in terms)
  return torch.cat([term.hold_still() for term in terms], 1)


def action_target(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Observation: where this action told the joints to go."""
  term = env.action_manager.get_term(action_name)
  assert isinstance(term, UpperBodyAction | GripperAction)
  return term.target
