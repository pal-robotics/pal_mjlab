"""A table with a small box and a crate on it, anywhere where there is room for both."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.entity import EntityCfg
from mjlab.utils.lab_api.math import quat_apply

from pal_mjlab.photoreal.camera_mount import TORSO_D435I, in_picture
from pal_mjlab.photoreal.demo_scene import table_parts, table_spec
from pal_mjlab.tasks.manipulation.eurobox.shape import (
  HEIGHTS,
  LENGTH,
  WIDTH,
)
from pal_mjlab.tasks.manipulation.scenarios.scenario import Addresses, Scenario, Values
from pal_mjlab.tasks.manipulation.scenarios.scene import (
  box_cfg,
  crate_cfg,
  put,
  put_box,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

CRATES = (
  "eurobox_ribbed_120",
  "eurobox_ribbed_170",
  "eurobox_ribbed_240",
  "eurobox_ribbed_320",
)
CRATE_ENTITIES = tuple(name.replace("eurobox_ribbed", "crate") for name in CRATES)
CRATE_HEIGHTS = tuple(int(name.split("_")[-1]) / 1000 for name in CRATES)
OWN_CRATE = CRATES.index("eurobox_ribbed_240")
"""The one that we have."""
assert set(CRATE_HEIGHTS) < set(HEIGHTS)

_AWAY = 30.0
"""Metres behind the robot, where the crates that are not in use hang in the air, and the table
stands for robots of other scenarios."""
_TO_CRATE = 0.05
_TO_EDGE = 0.02
"""Metres that are free around the box."""
_CANDIDATES = 64

_WAIST = (-0.0918, 0.0, 0.0656)
"""From the robot's base to where the waist turns, metres. The torso camera turns with it."""
_WAIST_TURN = 1.17
"""Radians to each side."""
_VIEW_HEIGHTS = (0.65, 0.75, 0.85, 0.95)
"""Metres to the base. The lowest that the action allows is 0.61: this leaves a margin."""


@dataclass(frozen=True)
class TableRanges:
  """Metres, kilograms and degrees, drawn evenly. Places are from the robot's origin, along
  and across the table."""

  table_height: tuple[float, float] = (0.70, 0.90)
  table_depth: tuple[float, float] = (0.65, 0.85)
  table_width: tuple[float, float] = (1.3, 1.7)
  table_edge: tuple[float, float] = (0.25, 0.35)
  """How far ahead its near edge is."""
  table_aside: tuple[float, float] = (-0.10, 0.10)
  """How far its middle is to the left of the robot."""
  table_turn: tuple[float, float] = (-10.0, 10.0)
  """About the robot, with all that is on it: nobody stands square to a table."""
  box_long: tuple[float, float] = (0.08, 0.15)
  box_short: tuple[float, float] = (0.04, 0.06)
  """Each of the other two sides."""
  box_mass: tuple[float, float] = (0.05, 0.5)
  box_ahead: tuple[float, float] = (0.20, 0.80)
  box_aside: tuple[float, float] = (-0.60, 0.60)
  box_turn: tuple[float, float] = (-180.0, 180.0)
  crate_ahead: tuple[float, float] = (0.45, 0.80)
  crate_aside: tuple[float, float] = (-0.35, 0.35)
  """Both only as far as the table reaches."""
  crate_turn: tuple[float, float] = (-180.0, 180.0)
  crate_weight: tuple[float, float] = (0.8, 1.2)
  """Of what `eurobox_weight` gives."""
  crate_friction: tuple[float, float] = (0.2, 0.5)
  own_crate_share: float = 0.5
  highest_rim: float = 1.10
  """Over the floor. Tables under a tall crate are lower."""


def _parked(number: int) -> tuple[float, float, float]:
  return (-_AWAY, float(number), 1.0)


def _heights(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.tensor(CRATE_HEIGHTS, device=env.device)


class Table(Scenario):
  """The robot stands at a table with the box and one of four crates on it."""

  name = "table"
  title = ""
  offers = ("box_half", "box_mass", "crate", "crate_stands_at")
  crates = dict(zip(CRATE_ENTITIES, CRATE_HEIGHTS, strict=True))
  furniture = {"table": "table"}
  surfaces = {"table": ("top",)}
  materials = {
    "table/top": "table",
    "table/legs": "",
    "box/paint": "photoreal_Cardboard.*",
  }

  def __init__(self, ranges: TableRanges | None = None) -> None:
    self.ranges = ranges or TableRanges()

  def entities(self) -> dict[str, EntityCfg]:
    crates = {
      entity: crate_cfg(name, _parked(number))
      for number, (entity, name) in enumerate(zip(CRATE_ENTITIES, CRATES, strict=True))
    }
    away = EntityCfg.InitialStateCfg(pos=(-_AWAY, -3.0, 0.0))
    table = EntityCfg(spec_fn=table_spec, init_state=away)
    return {"table": table, "box": box_cfg(), **crates}

  def draw_layout(
    self, env: ManagerBasedRlEnv, number: int, ranges: TableRanges
  ) -> Values:
    return _draw_layout(env, number, ranges)

  def draw_poses(
    self, env: ManagerBasedRlEnv, layout: Values, ranges: TableRanges
  ) -> Values:
    box, crate = _draw_places(layout, _heights(env), ranges)
    table = layout["table_height"]
    return {
      "box": _pose(box, table + layout["box_half"][:, 2]),
      "crate": _pose(crate, table),
    }

  def facts(self, layout: Values) -> Values:
    return {
      "box_half": layout["box_half"],
      "box_mass": layout["box_mass"],
      "crate": layout["crate"],
      "crate_stands_at": layout["table_height"],
    }

  def complete(self, layout: Values) -> Values:
    # Once tables always stood square, right in front of the robot.
    square = torch.zeros_like(layout["table_edge"])
    return {"table_aside": square, "table_turn": square.clone(), **layout}

  def movers(self, env: ManagerBasedRlEnv, layout: Values) -> dict[str, Addresses]:
    box = env.scene["box"].indexing
    crates = [env.scene[name].indexing for name in CRATE_ENTITIES]
    used = layout["crate"]
    return {
      "box": (box.free_joint_q_adr[None], box.free_joint_v_adr[None]),
      "crate": (
        torch.stack([one.free_joint_q_adr for one in crates])[used],
        torch.stack([one.free_joint_v_adr for one in crates])[used],
      ),
    }

  def put_up(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, layout: Values, poses: Values
  ) -> None:
    model, scene, rows = env.sim.model, env.scene, env_ids[:, None]
    table = scene["table"].indexing.geom_ids
    sizes = (layout[f"table_{size}"] for size in ("height", "depth", "width"))
    model.geom_pos[rows, table], model.geom_size[rows, table] = table_parts(*sizes)
    edge, aside, turn = (layout[f"table_{name}"] for name in ("edge", "aside", "turn"))
    place = _about_robot(torch.stack([edge, aside, 0 * edge], 1), turn)
    put(env, env_ids, "table", _pose(place, 0 * edge))
    put_box(env, env_ids, "box", layout["box_half"], layout["box_mass"], poses["box"])

    # All crates at once: this runs at almost every step of a training.
    crates, default = (
      [scene[name].indexing for name in CRATE_ENTITIES],
      env.sim.get_default_field,
    )
    bodies = torch.cat([ids.body_ids for ids in crates])
    geoms = torch.cat([ids.geom_ids for ids in crates])
    positions = torch.stack([ids.free_joint_q_adr for ids in crates])
    speeds = torch.stack([ids.free_joint_v_adr for ids in crates])
    weight, each = layout["crate_weight"][:, None], rows[..., None]
    model.body_mass[rows, bodies] = default("body_mass")[bodies] * weight
    model.body_inertia[rows, bodies] = (
      default("body_inertia")[bodies] * weight[..., None]
    )
    inverse = default("body_invweight0")[bodies] / weight[..., None]
    model.body_invweight0[rows, bodies] = inverse
    model.dof_invweight0[each, speeds] = (
      default("dof_invweight0")[speeds] / weight[..., None]
    )
    model.geom_friction[rows, geoms, 0] = layout["crate_friction"][:, None]

    used = layout["crate"][:, None] == torch.arange(len(crates), device=env.device)
    parked = [(*_parked(number), 1.0, 0.0, 0.0, 0.0) for number in range(len(crates))]
    crate = poses["crate"]
    places = torch.where(used[..., None], crate[:, None], crate.new_tensor(parked))
    places[..., :3] += scene.env_origins[env_ids, None]
    model.body_gravcomp[rows, bodies] = (~used).float()
    env.sim.data.qpos[each, positions] = places
    env.sim.data.qvel[each, speeds] = 0.0


def _pose(place: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
  """(n, 7) poses of what stands upright at (n, 3) places: x, y and radians."""
  x, y, turn = place.unbind(1)
  zero = torch.zeros_like(x)
  return torch.stack([x, y, height, (turn / 2).cos(), zero, zero, (turn / 2).sin()], 1)


def _between(
  low: float | torch.Tensor, high: float | torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
  return low + (high - low) * torch.rand_like(like)


def _draw_layout(
  env: ManagerBasedRlEnv, number: int, ranges: TableRanges
) -> dict[str, torch.Tensor]:
  row, heights = torch.zeros(number, device=env.device), _heights(env)
  # A crate whose rim is too high even on the lowest table is never drawn.
  shares = torch.full_like(heights, (1 - ranges.own_crate_share) / (len(CRATES) - 1))
  shares[OWN_CRATE] = ranges.own_crate_share
  shares *= ranges.table_height[0] + heights <= ranges.highest_rim
  crate = torch.multinomial(shares, number, replacement=True)
  low, high = ranges.table_height
  highest = (ranges.highest_rim - heights[crate]).clamp(max=high)
  sides = [_between(*side, row) for side in (ranges.box_long, *2 * [ranges.box_short])]
  return {
    "crate": crate,
    "table_height": _between(low, highest, row),
    "table_depth": _between(*ranges.table_depth, row),
    "table_width": _between(*ranges.table_width, row),
    "table_edge": _between(*ranges.table_edge, row),
    "table_aside": _between(*ranges.table_aside, row),
    "table_turn": torch.deg2rad(_between(*ranges.table_turn, row)),
    "box_half": torch.stack(sides, 1) / 2,
    "box_mass": _between(*ranges.box_mass, row),
    "crate_weight": _between(*ranges.crate_weight, row),
    "crate_friction": _between(*ranges.crate_friction, row),
  }


def _draw_places(
  layout: dict[str, torch.Tensor], heights: torch.Tensor, ranges: TableRanges
) -> tuple[torch.Tensor, torch.Tensor]:
  """Where the box and the crate stand, (n, 3) each: x, y and radians.

  The first of many places that is free, in reach and in view gets the box. Where there is
  none, the crate goes to the far corner of the table, and the box tries again. All of it is
  worked out along and across the table, and turned with it at the end.
  """
  depth, edge = layout["table_depth"], layout["table_edge"]
  end, side = edge + depth, layout["table_width"] / 2
  right, left = layout["table_aside"] - side, layout["table_aside"] + side
  turn = torch.deg2rad(_between(*ranges.crate_turn, edge))
  # The crate's corners stay on the table. On a table too shallow for that it is in the
  # middle, and they stand out by 4 cm at most.
  cos, sin = turn.cos().abs() / 2, turn.sin().abs() / 2
  reach = torch.minimum(LENGTH * cos + WIDTH * sin, depth / 2)
  aside = LENGTH * sin + WIDTH * cos
  low, high = ranges.crate_ahead
  x = _between_these(edge + reach, end - reach, low, high)
  low, high = ranges.crate_aside
  y = _between_these(right + aside, left - aside, low, high)
  crate = torch.stack([x, y, turn], 1)
  far = torch.stack(
    [end - reach, torch.where(y < 0, right + aside, left - aside), turn], 1
  )

  rim = layout["table_height"] + heights[layout["crate"]]
  box, fits = _draw_box(layout, crate, rim, ranges)
  if not fits.all():
    other, _ = _draw_box(layout, far, rim, ranges)
    box = torch.where(fits[:, None], box, other)
    crate = torch.where(fits[:, None], crate, far)
  turn = layout["table_turn"]
  return _about_robot(box, turn), _about_robot(crate, turn)


def _between_these(
  first: torch.Tensor, last: torch.Tensor, low: float, high: float
) -> torch.Tensor:
  """Drawn from `low` to `high`, as far as that is between `first` and `last`."""
  start = first.clamp(min=low).minimum(last)
  return _between(start, last.clamp(max=high).maximum(start), first)


def _draw_box(
  layout: dict[str, torch.Tensor],
  crate: torch.Tensor,
  rim: torch.Tensor,
  ranges: TableRanges,
) -> tuple[torch.Tensor, torch.Tensor]:
  """A place for the box, (n, 3), along and across the table, and whether it is good."""
  half, edge = layout["box_half"], layout["table_edge"][:, None]
  tries = half.new_zeros((len(half), _CANDIDATES))
  x, y = _between(*ranges.box_ahead, tries), _between(*ranges.box_aside, tries)
  places = torch.stack([x, y, torch.deg2rad(_between(*ranges.box_turn, tries))], -1)

  crate, crate_half = crate[:, None], half.new_tensor([LENGTH / 2, WIDTH / 2])
  corners = _corners(places, half[:, None, :2])
  # The shortest way between two rectangles ends at a corner of one of them.
  gap = torch.minimum(
    _to_rectangle(corners, crate, crate_half),
    _to_rectangle(_corners(crate, crate_half), places, half[:, None, :2]),
  )
  ahead = corners[..., 0]
  sideways = (corners[..., 1] - layout["table_aside"][:, None, None]).abs()
  end, side = edge + layout["table_depth"][:, None], layout["table_width"][:, None] / 2
  to_edge = torch.stack(
    [ahead.amin(-1) - edge, end - ahead.amax(-1), side - sideways.amax(-1)]
  )
  room = torch.minimum(gap - _TO_CRATE, to_edge.amin(0) - _TO_EDGE)
  up = (layout["table_height"] + half[:, 2])[:, None].expand_as(x)
  turn = layout["table_turn"][:, None]
  seen = torch.cat([_about_robot(places, turn)[..., :2], up[..., None]], -1)
  good = (room >= 0) & _can_be_seen(seen, _about_robot(crate, turn), rim[:, None])
  best = torch.where(good, torch.inf, room).argmax(1)
  rows = torch.arange(len(half), device=half.device)
  return places[rows, best], good[rows, best]


def _turned(points: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
  x, y = points.unbind(-1)
  return torch.stack(
    [turn.cos() * x - turn.sin() * y, turn.sin() * x + turn.cos() * y], -1
  )


def _about_robot(place: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
  """Places (..., 3), x, y and radians, turned about the robot's origin."""
  return torch.cat(
    [_turned(place[..., :2], turn), (place[..., 2] + turn)[..., None]], -1
  )


def _corners(place: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
  """(..., 4, 2) of a rectangle at x, y and radians (..., 3)."""
  signs = place.new_tensor([[1, 1], [1, -1], [-1, -1], [-1, 1]])
  return _turned(signs * half[..., None, :], place[..., 2:]) + place[..., None, :2]


def _to_rectangle(
  points: torch.Tensor, place: torch.Tensor, half: torch.Tensor
) -> torch.Tensor:
  """Metres from the nearest of the points (..., p, 2) to a rectangle, under 0 inside."""
  local = _turned(points - place[..., None, :2], -place[..., 2:])
  out = local.abs() - half[..., None, :]
  return (out.clamp(min=0).norm(dim=-1) + out.amax(-1).clamp(max=0)).amin(-1)


def _can_be_seen(
  points: torch.Tensor, crate: torch.Tensor, rim: torch.Tensor
) -> torch.Tensor:
  """Whether the camera sees these points (..., 3) in some posture, past the crate.

  The robot stands upright at some height and turns its waist towards them.
  """
  waist, eye = points.new_tensor(_WAIST), points.new_tensor(TORSO_D435I.pos)
  ahead, aside, _ = (points - waist).unbind(-1)
  turn = torch.atan2(aside, ahead).clamp(-_WAIST_TURN, _WAIST_TURN)
  zero = torch.zeros_like(turn)
  quat = torch.stack([(turn / 2).cos(), zero, zero, (turn / 2).sin()], -1)
  start = waist + quat_apply(quat, eye.expand_as(points))
  up = points.new_tensor([[0, 0, height] for height in _VIEW_HEIGHTS])
  up = up.view(-1, *[1] * (points.dim() - 1), 3)
  behind = _is_behind(points, start + up, crate, rim)
  body = (waist + up).expand(-1, *points.shape)
  seen = in_picture(points.expand_as(body), quat.expand(len(body), *quat.shape), body)
  return (seen & ~behind).any(0)


def _is_behind(
  points: torch.Tensor, eye: torch.Tensor, crate: torch.Tensor, rim: torch.Tensor
) -> torch.Tensor:
  """Whether the crate stands between the eye and these points beside it."""
  start = _turned(eye[..., :2] - crate[..., :2], -crate[..., 2])
  way = _turned(points[..., :2] - crate[..., :2], -crate[..., 2]) - start
  half = points.new_tensor([LENGTH / 2, WIDTH / 2])
  # The part of the way that is over the crate, from 0 at the eye to 1.
  sides = torch.stack([-half - start, half - start]) / way
  enters = sides.amin(0).amax(-1).clamp(min=0)
  leaves = sides.amax(0).amin(-1).clamp(max=1)
  return (enters < leaves) & (torch.lerp(eye[..., 2], points[..., 2], leaves) < rim)
