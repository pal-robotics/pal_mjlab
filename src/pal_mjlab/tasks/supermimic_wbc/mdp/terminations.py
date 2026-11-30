"""The WBC terminations.

The failures are single definitions (``@imaginable_termination``): a smooth probability,
above 0.5 exactly where the WBC task's condition holds, so imagination ends imagined
episodes where the simulator does (a learned failure head can be exploited). The clip's
end is the command's (``WbcCommandModel.done``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from pal_mjlab.rl.supermimic.imagination import Batch, imaginable_termination
from pal_mjlab.tasks.supermimic.mdp import tracking

from .commands import WbcMotionCommand
from .rewards import tracked_bodies

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["motion_end", "bad_anchor_height", "bad_anchor_ori", "bad_body_height"]


def motion_end(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """The step ran to the clip's last frame, or to the end of a held pose."""
  return cast(WbcMotionCommand, env.command_manager.get_term(command_name)).at_clip_end


@imaginable_termination
def bad_anchor_height(b: Batch, threshold: float, width: float = 0.01) -> torch.Tensor:
  """mjlab's ``bad_anchor_pos_z_only``: |anchor height error| > ``threshold`` (m),
  smoothed over ``width`` (m)."""
  robot, ref = tracked_bodies(b)
  error = (ref.pos[:, 0, 2] - robot.pos[:, 0, 2]).abs()
  return torch.sigmoid((error - threshold) / width)


@imaginable_termination
def bad_anchor_ori(b: Batch, threshold: float, width: float = 0.01) -> torch.Tensor:
  """mjlab's ``bad_anchor_ori``: the projected gravity's z differs by more than
  ``threshold``, smoothed over ``width``."""
  robot, ref = tracked_bodies(b)
  error = (
    tracking.projected_gravity_z(ref.quat[:, 0])
    - tracking.projected_gravity_z(robot.quat[:, 0])
  ).abs()
  return torch.sigmoid((error - threshold) / width)


@imaginable_termination
def bad_body_height(
  b: Batch, threshold: float, body_names: tuple[str, ...], width: float = 0.01
) -> torch.Tensor:
  """mjlab's ``bad_motion_body_pos_z_only``: a body's height differs from the reference's
  (re-anchored on the robot, which keeps the reference's heights) by more than
  ``threshold`` (m), smoothed over ``width`` (m). The bodies are among the command's."""
  names = b.command_model.cmd.cfg.body_names
  missing = [n for n in body_names if n not in names]
  if missing:
    raise ValueError(f"bad_body_height: {missing} are not command bodies {names}.")
  idx = [names.index(n) for n in body_names]
  robot, ref = tracked_bodies(b)
  rel_pos, _ = tracking.relative_reference(ref, robot)
  error = (rel_pos[:, idx, 2] - robot.pos[:, idx, 2]).abs().max(dim=-1).values
  return torch.sigmoid((error - threshold) / width)
