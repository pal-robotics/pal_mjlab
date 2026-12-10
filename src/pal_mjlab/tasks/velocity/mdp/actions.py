"""Custom MDP actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


@dataclass(kw_only=True)
class ArmCommandJointPositionActionCfg(JointPositionActionCfg):
  """Joint position action whose arm targets are relative to an arm command.

  target = offset + scale * action, where the offset of the joints of the arm
  command (``arm_command_name``, which must expose ``joint_names``) is the
  current commanded arm pose instead of the default pose. A zero action holds
  the commanded arm pose; the policy only adds residuals (e.g. to compensate the
  sag under a payload). Other joints keep the default offset.
  """

  arm_command_name: str = "arm_pose"
  extra_command_names: tuple[str, ...] = ()
  """More joint-pose commands handled like the arm command (e.g. the torso posture
  ``pelvis_pose``): their joints also get the command as offset and a zero
  residual on reset."""
  init_hold_current_pose: bool = True
  """On reset, set the previous actions to the ones that hold the current joint
  positions (zero residual for the arms), instead of zeros. Matches a switch from
  another controller (e.g. WBC) whose last targets are the current pose: the
  deployer initializes the last action the same way, (q - default) / scale for
  the other joints and 0 for the command joints (arms, pelvis), so there is no
  jump at the switch."""

  def build(self, env: ManagerBasedRlEnv) -> ArmCommandJointPositionAction:
    return ArmCommandJointPositionAction(self, env)


class ArmCommandJointPositionAction(JointPositionAction):
  cfg: ArmCommandJointPositionActionCfg

  def __init__(self, cfg: ArmCommandJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    assert isinstance(self._offset, torch.Tensor), "Requires use_default_offset."
    self._command_columns: dict[str, torch.Tensor] = {}
    for name in (cfg.arm_command_name, *cfg.extra_command_names):
      term = env.command_manager.get_term(name)
      command_joints = list(term.joint_names)  # type: ignore[attr-defined]
      missing = [n for n in command_joints if n not in self._target_names]
      if missing:
        raise ValueError(f"Command '{name}' joints not in the action: {missing}")
      self._command_columns[name] = torch.tensor(
        [self._target_names.index(n) for n in command_joints],
        device=self.device,
        dtype=torch.long,
      )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if not self.cfg.init_hold_current_pose:
      return
    ids = slice(None) if env_ids is None else env_ids
    q = self._entity.data.joint_pos[ids][:, self._target_ids]
    assert isinstance(self._offset, torch.Tensor)
    scale = self._scale[ids] if isinstance(self._scale, torch.Tensor) else self._scale
    hold = (q - self._offset[ids]) / scale
    # Command joints: the commands (reset after the actions) put them at the
    # commanded pose, which is their offset.
    for columns in self._command_columns.values():
      hold[:, columns] = 0.0
    self._raw_actions[ids] = hold
    # The action manager zeroed its history right before resetting the terms. This
    # term must be the only one, so its columns are the whole action vector.
    manager = self._env.action_manager
    assert manager.total_action_dim == self.action_dim
    manager._action[ids] = hold  # noqa: SLF001
    manager._prev_action[ids] = hold  # noqa: SLF001
    manager._prev_prev_action[ids] = hold  # noqa: SLF001

  def process_actions(self, actions: torch.Tensor) -> None:
    assert isinstance(self._offset, torch.Tensor)
    for name, columns in self._command_columns.items():
      command = self._env.command_manager.get_command(name)
      assert command is not None
      self._offset[:, columns] = command
    super().process_actions(actions)
