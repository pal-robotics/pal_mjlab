"""A joint position action whose targets can ramp, as pal_policy_controller's do."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["RampedJointPositionAction", "RampedJointPositionActionCfg"]


class RampedJointPositionAction(JointPositionAction):
  """With ``target_ramp``, the actuators track a reference that moves in a straight
  line from where it is to each target and reaches it in the physics steps of a
  policy step, as pal_policy_controller's target_ramp gives the drives. The ramp
  starts where the actuators are, at first and after a reset."""

  cfg: RampedJointPositionActionCfg

  def __init__(self, cfg: RampedJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._reference = torch.zeros_like(self._processed_actions)
    self._ramp_steps_left = 0
    # The envs whose ramp starts where their actuators are.
    self._restart = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

  @property
  def target_ramp(self) -> bool:
    """Whether the actuators get a ramp to each target."""
    return self.cfg.target_ramp

  @property
  def ramp_start_action(self) -> torch.Tensor:
    """The action whose targets are where the ramp to the next targets starts: the
    last action, but where the actuators are after a reset."""
    return (self._ramp_start() - self._offset) / self._scale

  def _ramp_start(self) -> torch.Tensor:
    data = self._entity.data
    ids = self._target_ids
    position = data.joint_pos[:, ids] + data.encoder_bias[:, ids]
    return torch.where(self._restart[:, None], position, self._reference)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    if not self.cfg.target_ramp:
      return
    # A reset has moved the robot by now, which it had not when it reset this term.
    self._reference = self._ramp_start()
    self._restart[:] = False
    self._ramp_steps_left = self._env.cfg.decimation

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._restart[slice(None) if env_ids is None else env_ids] = True

  def apply_actions(self) -> None:
    if not self.cfg.target_ramp:
      super().apply_actions()
      return
    if self._ramp_steps_left > 0:
      self._reference = (
        self._reference
        + (self._processed_actions - self._reference) / self._ramp_steps_left
      )
      self._ramp_steps_left -= 1
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    self._entity.set_joint_position_target(
      self._reference - encoder_bias, joint_ids=self._target_ids
    )


@dataclass(kw_only=True)
class RampedJointPositionActionCfg(JointPositionActionCfg):
  target_ramp: bool = False
  """Ramp the actuators' targets as pal_policy_controller's target_ramp does."""

  def build(self, env: ManagerBasedRlEnv) -> RampedJointPositionAction:
    return RampedJointPositionAction(self, env)
