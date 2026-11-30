"""Curriculum of the WBC task: gentler episode starts early in training.

Episodes start at the reference with the WBC reset noise (root pose and velocity offsets);
at the start of training most of them fail within half a second, so the replay buffer holds
little but falls. The noise is scaled down at first and ramped back to its full range.
Imagination never sees the reset noise, so the curriculum needs no imagined counterpart.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers import CurriculumTermCfg

__all__ = ["reset_noise_ramp"]


class reset_noise_ramp:
  """Scales the motion command's ``pose_range`` and ``velocity_range`` by ``start_scale``
  at env step 0, rising linearly to 1 (the configured ranges) at ``ramp_steps`` env steps
  (``common_step_counter``: one per vector env step, as the WBC reward curriculum)."""

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    command = env.command_manager.get_term(cfg.params["command_name"])
    self._pose = dict(command.cfg.pose_range)
    self._velocity = dict(command.cfg.velocity_range)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    start_scale: float = 0.5,
    ramp_steps: int = 50_000,
  ) -> dict[str, float]:
    del env_ids
    progress = min(1.0, env.common_step_counter / max(1, ramp_steps))
    scale = start_scale + (1.0 - start_scale) * progress
    cfg = env.command_manager.get_term(command_name).cfg
    cfg.pose_range = {k: (lo * scale, hi * scale) for k, (lo, hi) in self._pose.items()}
    cfg.velocity_range = {k: (lo * scale, hi * scale) for k, (lo, hi) in self._velocity.items()}
    return {"scale": scale}
