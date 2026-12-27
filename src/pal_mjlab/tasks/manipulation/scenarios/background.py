"""Puts any background behind any scenario."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from pal_mjlab.photoreal.sensor import PhotorealCamera, stand_anywhere
from pal_mjlab.tasks.manipulation.scenarios.places import places, split
from pal_mjlab.tasks.manipulation.scenarios.scenario import Landmark

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def stand_in_background(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, sensor_name: str
) -> None:
  """For `randomize_look`: gives each robot a place in one of the camera's rooms.

  Which background it is, is drawn by the shares. If it has rooms that belong to something in
  the robot's scenario, as a showroom to the machine in its middle, it is one of these, and is
  put where it belongs. Else it is any room of it with space for the scenario.
  """
  camera = env.scene[sensor_name]
  owner, group = camera.pool.belongs_to, camera.pool.group_of_spot
  has_space = camera.pool.clear_headings.any(1)
  for scenario, chosen in split(env, env_ids):
    marks = scenario.landmarks(places(env).layout_of(chosen))
    at_home = torch.tensor([name in marks for name in owner], device=env.device)
    is_home = (
      torch.zeros_like(camera.pool.shares).index_add(0, group, at_home.float()) > 0
    )
    allowed = torch.where(is_home[group], at_home, has_space)
    if not allowed.any():
      raise ValueError(f"none of the camera's rooms has space for {scenario.name}")
    stand_anywhere(env, chosen, camera, allowed)
    for name, mark in marks.items():
      if name in owner:
        _line_up(env, chosen, camera, name, mark)


def _line_up(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  camera: PhotorealCamera,
  name: str,
  mark: Landmark,
) -> None:
  """Those of the robots that are in a room that belongs to this landmark see it from the
  nearest of its places."""
  pool, (origin, turn) = camera.pool, mark
  spot = wp.to_torch(camera.rooms.spot)[env_ids].long()
  pack = torch.tensor(pool.pack_of_spot, device=env.device)
  belongs = torch.tensor([one == name for one in pool.belongs_to], device=env.device)
  mine = belongs[spot]
  if not mine.any():
    return
  origin, turn, spot = origin[mine], turn[mine], spot[mine]
  # Where the robot stands, as the landmark has it.
  x, y = -origin[:, 0], -origin[:, 1]
  cos, sin = turn.cos(), turn.sin()
  robot = torch.stack([cos * x + sin * y, cos * y - sin * x], 1)
  points = wp.to_torch(pool.spot_points)[:, :2]
  away = (points[None] - robot[:, None]).norm(dim=2)
  away[pack[None] != pack[spot][:, None]] = torch.inf
  chosen = env_ids[mine]
  camera.align(chosen, away.argmin(1), origin + env.scene.env_origins[chosen], turn)
