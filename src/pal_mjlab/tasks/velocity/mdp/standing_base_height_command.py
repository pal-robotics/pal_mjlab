from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class StandingBaseHeightCommand(CommandTerm):
  """Base height offset (m) from nominal, non-zero only while told to stand.

  The command moves at ``max_speed`` towards a sampled offset in envs whose
  velocity command is a standing one, and back to 0 in all others. It starts at 0
  on reset.
  """

  cfg: StandingBaseHeightCommandCfg

  def __init__(self, cfg: StandingBaseHeightCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._command = torch.zeros(self.num_envs, 1, device=self.device)
    self._target = torch.zeros_like(self._command)

  @property
  def command(self) -> torch.Tensor:
    """Current (ramped) height offset, shape ``(num_envs, 1)``."""
    return self._command

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    self._command[env_ids] = 0.0
    return super().reset(env_ids)

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    target = torch.empty(n, 1, device=self.device).uniform_(*self.cfg.offset_range)
    target[torch.rand(n, device=self.device) < self.cfg.rel_nominal_envs] = 0.0
    self._target[env_ids] = target

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      return  # Reset path: the ramp only advances with the env steps.
    twist = self._env.command_manager.get_term(self.cfg.velocity_command_name)
    goal = self._target * twist.is_standing_env.unsqueeze(-1)
    max_step = self.cfg.max_speed * self._env.step_dt
    self._command += (goal - self._command).clamp(-max_step, max_step)


@dataclass(kw_only=True)
class StandingBaseHeightCommandCfg(CommandTermCfg):
  """Configuration for :class:`StandingBaseHeightCommand`."""

  offset_range: tuple[float, float]
  """Range of the height offset from nominal (m), negative is lower."""

  rel_nominal_envs: float
  """Share of the samples that stand at the nominal height (offset exactly 0)."""

  max_speed: float
  """Speed (m/s) at which the command moves to a new offset."""

  velocity_command_name: str = "twist"
  """Velocity command that tells which envs stand; must be listed before this term."""

  def build(self, env: ManagerBasedRlEnv) -> StandingBaseHeightCommand:
    return StandingBaseHeightCommand(self, env)
