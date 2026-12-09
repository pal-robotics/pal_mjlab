"""Action term that holds a set of joints at the position they were reset to."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class HoldDefaultJointPosActionCfg(ActionTermCfg):
  """Configuration for :class:`HoldDefaultJointPosAction`.

  Attributes:
    joint_names: Regex patterns selecting the joints to hold.
  """

  entity_name: str = "robot"
  joint_names: tuple[str, ...] = (r"arm_.*",)

  def build(self, env: ManagerBasedRlEnv) -> HoldDefaultJointPosAction:
    return HoldDefaultJointPosAction(self, env)


class HoldDefaultJointPosAction(ActionTerm):
  """Hold the selected joints at the position they had right after reset.

  On every reset the current joint positions are latched (reset events such as
  ``reset_joints_by_offset`` run before action terms reset, so their offsets are
  kept) and written as the position target each step. Before the first reset the
  target is ``default_joint_pos``.

  Takes no policy outputs (``action_dim == 0``). Needed because mjlab zeroes
  ``joint_pos_target`` on reset, so joints that no other action term drives
  would otherwise be servoed to q = 0 instead of the reset pose.

  Raises:
    ValueError: If ``joint_names`` matches no joint.
  """

  cfg: HoldDefaultJointPosActionCfg

  def __init__(self, cfg: HoldDefaultJointPosActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    joint_ids, _ = self._entity.find_joints(list(cfg.joint_names))
    if not joint_ids:
      raise ValueError(f"No joints matched patterns {cfg.joint_names}")
    self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self._raw_action = torch.zeros(self.num_envs, 0, device=self.device)
    self._hold_pos = self._entity.data.default_joint_pos[:, self._joint_ids].clone()

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_action

  def process_actions(self, actions: torch.Tensor) -> None:
    del actions

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._hold_pos[env_ids] = self._entity.data.joint_pos[env_ids][:, self._joint_ids]

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(self._hold_pos, joint_ids=self._joint_ids)
