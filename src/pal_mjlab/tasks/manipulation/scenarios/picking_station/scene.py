"""Mecalux's picking station for people, with Kangaroo in the operator's place.

A box lies in the crate on the tilted ramp behind the counter, and belongs into the crate below
the opening that the robot stands at. Where things are comes from `measurements.yaml`, in the
station's own frame: metres, z up from the showroom's floor, below the middle of the counter's
front edge, +x into the station, +y to the operator's left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

from pal_mjlab.tasks.manipulation.eurobox.shape import (
  FLOOR,
  INNER_LENGTH,
  INNER_WIDTH,
)
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_spec
from pal_mjlab.tasks.manipulation.scenarios.picking_station.conveyor import (
  HEAVY,
  Conveyor,
  carry,
  move_crates,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.foam import (
  foam_contact,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.measures import (
  measures,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.spec import (
  LIGHTS,
  add_sticker,
  crate_places,
  station_spec,
)
from pal_mjlab.tasks.manipulation.scenarios.places import places
from pal_mjlab.tasks.manipulation.scenarios.scenario import (
  Addresses,
  Landmark,
  Scenario,
  Values,
)
from pal_mjlab.tasks.manipulation.scenarios.scene import box_cfg, put, put_box

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_M = measures()
_PITCH = _M.openings.pitch
_ORDER_HEIGHT = _M.order_crates.size[2]
_TILT = math.radians(_M.full_crate.tilt)
_PARKED = (-60.0, 0.0, 0.0)
"""Where the station is for robots of other scenarios."""
_EDGE = (_M.waiting_crate.bottom_z - _M.full_crate.z) / math.sin(_TILT)
"""Metres up the ramp, from where the tilted crate rests, to where its middle is at the edge of
the rollers behind."""
_TIPPING = 0.12
"""Metres before and behind that edge on which it tips."""
_CELLS = (3, 2)
"""Several boxes start in cells of the crate's floor, so many along its length and width."""
_FEET = ".*_foot.*_collision"
_LOWERED = _M.platform.height_low
HIGHEST = 0.54
"""Metres. There the mat's rear edge meets the panel that curves back below the counter."""
_NEAREST = (
  (_LOWERED, 0.25),
  (0.25, 0.284),
  (0.30, 0.320),
  (0.35, 0.349),
  (0.40, 0.372),
  (0.45, 0.390),
  (0.50, 0.402),
  (HIGHEST, 0.418),
)
"""How high the mat is, and how far the counter's edge then has to be ahead of a robot that
looks straight at it, so that its legs stay 5 mm away from the padded panels at any height of
its base, 0.61 to 0.95 m."""
_LEGS = 0.16
"""Metres from the robot's middle to where a thigh is furthest ahead."""
_LIFT = 0.05
"""Metres over the floor, inside both parts of the platform, where what lifts the mat begins."""
_GAP = 0.001
"""Metres between a box and the wall that it leans on."""


@dataclass(frozen=True)
class StationRanges:
  """Metres, kilograms and degrees, drawn evenly. What is not here is as measured."""

  platform: tuple[float, float] = (0.194, 0.210)
  """How high the mat that the robot stands on is over the showroom's floor, from 0.19 to
  `HIGHEST`. An operator can adjust it. Lowered, it is measured to 0.202, give or take 8 mm. One
  photograph shows it at 0.299. How high the real one goes is not known."""
  sink: tuple[float, float] = (0.002, 0.006)
  """How far a sole with 40 kg on it sinks into the platform, which is made of foam. A guess:
  nobody measured it. Not above 6 mm, see `foam.py`."""
  ahead: tuple[float, float] = (0.0, 0.04)
  """How much further from the counter's edge the robot stands than it has to, see `nearest`."""
  aside: tuple[float, float] = (-0.04, 0.04)
  """How far the middle of its opening is to its left."""
  turn: tuple[float, float] = (-4.0, 4.0)
  """The station, about the robot."""
  left_share: float = 0.5
  """How often the tilted crate is on the left lane of the ramp, and the robot at the third
  opening from the left. Else both are mirrored: on the right lane, at the fourth."""
  box_long: tuple[float, float] = (0.08, 0.15)
  box_short: tuple[float, float] = (0.04, 0.06)
  """Each of the other two sides."""
  box_mass: tuple[float, float] = (0.05, 0.5)
  box_up: tuple[float, float] = (0.0, 0.18)
  """How far up the tilted crate's floor a box begins, from its lower wall. Hands do not get
  further than about 0.22 m."""
  box_along: tuple[float, float] = (-0.2, 0.2)
  """Where its middle is along that wall."""
  crate_friction: tuple[float, float] = (0.2, 0.5)
  """On the tilted floor, boxes slide down below 0.30. Those begin at the lower wall."""


def _carried_crate(height: float, label_ahead: bool = False) -> mujoco.MjSpec:
  """A crate that a conveyor carries: see `conveyor.py`. Its label is on the short side, as
  usual, or on the long one that looks at the operator from the ramp."""
  spec = eurobox_spec(height)
  if label_ahead:
    add_sticker(spec)
    label = spec.geom("label")
    label.meshname = label.material = "crate_sticker"
  spec.body("eurobox").gravcomp = 1.0
  spec.geom("eurobox").mass = HEAVY
  _only_touch_what_is_free(spec)
  return spec


def _neighbours(height: float) -> mujoco.MjSpec:
  """The crates under the other openings, seen from the one at the robot. The hands only get
  to those right beside it, so only these can be touched."""
  spec = eurobox_spec(height, with_label=False)
  crate = spec.body("eurobox")
  spec.delete(crate.joints[0])
  shapes = [geom for geom in crate.geoms if geom.type == mujoco.mjtGeom.mjGEOM_BOX]
  for shape in shapes:
    for side in (-1, 1):
      crate.add_geom(
        name=f"{shape.name.removesuffix('_collision')}_{side:+d}_collision",
        type=shape.type,
        size=shape.size,
        pos=shape.pos + [0, side * _PITCH, 0],
        mass=0,
        group=shape.group,
        priority=shape.priority,
        friction=shape.friction,
      )
    spec.delete(shape)
  seen = spec.geom("eurobox")  # `put_up` moves it to the side with three openings.
  for place in (-2, -1, 1, 2):
    crate.add_geom(
      name=f"eurobox_{place:+d}",
      type=seen.type,
      meshname=seen.meshname,
      material=seen.material,
      pos=[0, place * _PITCH, 0],
      mass=0,
      contype=0,
      conaffinity=0,
      group=seen.group,
    )
  seen.pos = [0, -3 * _PITCH, 0]
  _only_touch_what_is_free(spec)
  return spec


def nearest(platform: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
  """How far the counter's edge has to be ahead of the robot, (n,) metres, so that its legs do
  not touch the padded panels. The higher the mat, the nearer to its knees the panels are, and
  the further ahead its thighs."""
  heights, distances = platform.new_tensor(_NEAREST).unbind(1)
  above = torch.searchsorted(heights.contiguous(), platform).clamp(1, len(heights) - 1)
  low, high = heights[above - 1], heights[above]
  share = ((platform - low) / (high - low)).clamp(0, 1)
  straight = torch.lerp(distances[above - 1], distances[above], share)
  return straight + _LEGS * turn.abs().sin()


def _station() -> mujoco.MjSpec:
  """All that stands still. What the robot stands on is the simulation's ground, and
  `put_up` makes it soft, and brings the mat that is seen up to it."""
  spec = station_spec(crates=("waiting",))
  # The mat is 17 cm thick. What is under it when it is higher up is a guess: a dark box.
  dark = [0.03, 0.03, 0.035, 1]
  spec.add_material(name="station_lift", rgba=dark, roughness=0.9, metallic=0)
  mat = _M.platform
  middle, half = (mat.inner_front_x + mat.inner_back_x) / 2, mat.inner_half_length
  spec.body("platform_inner").add_geom(
    name="platform_lift",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[(mat.inner_back_x - mat.inner_front_x) / 2 - 0.03, half - 0.03, 0.001],
    pos=[middle, 0, _LIFT],
    material="station_lift",
    contype=0,
    conaffinity=0,
    group=2,
  )
  for geom in list(spec.geoms):
    if geom.name.startswith("platform_") and geom.name.endswith("_collision"):
      spec.delete(geom)
  _only_touch_what_is_free(spec)
  return spec


def _only_touch_what_is_free(spec: mujoco.MjSpec) -> None:
  """Robots and boxes touch it, but not each other's crates, the station or the ground."""
  for geom in spec.geoms:
    if geom.conaffinity:
      geom.contype = 0


class PickingStation(Scenario):
  """The robot stands at an opening of the counter with an open crate below it, before a tilted
  crate that a box lies in.

  Args:
    crate_height: of the tilted crate. The real one has 0.24 m, and hides the box from the
      upper torso camera. There are lower ones with the same outline.
    more_boxes: how many others lie in the tilted crate beside the entity "box".
  """

  name = "picking_station"
  title = "PickingStation"
  offers = ("box_half", "box_mass", "crate", "crate_stands_at")
  furniture = {"station": "station", "station_neighbours": "eurobox"}
  surfaces = {"station": ("counter_.*_collision", "rail_collision", "trim_collision")}
  materials = {
    **{f"station/station_{part}": "" for part in ("wood", "grey", "blue", "details")},
    "station/station_platform": "",
    "(box|station_box_.*)/paint": "photoreal_Cardboard.*",
  }

  def __init__(
    self,
    ranges: StationRanges | None = None,
    crate_height: float = _M.full_crate.size[2],
    more_boxes: int = 0,
  ) -> None:
    self.ranges = ranges or StationRanges()
    if more_boxes >= math.prod(_CELLS):
      raise ValueError(
        f"there is room for {math.prod(_CELLS)} boxes, not {more_boxes + 1}"
      )
    self.crates = {"station_full": crate_height, "station_goal": _ORDER_HEIGHT}
    self.boxes = tuple(f"station_box_{number + 1}" for number in range(more_boxes))
    self.ramp = Conveyor("ramp", {"station_full": _on_ramp})
    """The tilted crate, from its rest up the ramp and onto the rollers behind."""
    self.orders = Conveyor(
      "orders", {"station_goal": _in_order, "station_neighbours": _in_order}
    )
    """All crates under the openings, to the operator's left."""

  @property
  def conveyors(self) -> tuple[Conveyor, ...]:
    return self.ramp, self.orders

  def entities(self) -> dict[str, EntityCfg]:
    def parked(spec_fn, number: int) -> EntityCfg:
      x, y, z = _PARKED
      place = EntityCfg.InitialStateCfg(pos=(x - 5.0 * number, y, z))
      return EntityCfg(spec_fn=spec_fn, init_state=place)

    height = self.crates["station_full"]
    # Lower walls have no room for the large label.
    full = partial(_carried_crate, height, label_ahead=height > 0.2)
    boxes = {
      name: box_cfg((-25.0, 1.0 + number, 0.05))
      for number, name in enumerate(self.boxes)
    }
    return {
      "station": parked(_station, 0),
      "station_neighbours": parked(partial(_neighbours, _ORDER_HEIGHT), 1),
      "box": box_cfg(),
      "station_full": parked(full, 2),
      "station_goal": parked(partial(_carried_crate, _ORDER_HEIGHT), 3),
      **boxes,
    }

  def draw_layout(
    self, env: ManagerBasedRlEnv, number: int, ranges: StationRanges
  ) -> Values:
    if not 0.19 <= min(ranges.platform) <= max(ranges.platform) <= HIGHEST:
      raise ValueError(f"the mat goes from 0.19 to {HIGHEST} m, not {ranges.platform}")
    row = torch.zeros(number, device=env.device)
    platform = _between(ranges.platform, row)
    turn = torch.deg2rad(_between(ranges.turn, row))
    boxes = 1 + len(self.boxes)
    size = torch.rand((number, boxes, 3), device=env.device)
    low = size.new_tensor([ranges.box_long[0], *2 * [ranges.box_short[0]]])
    high = size.new_tensor([ranges.box_long[1], *2 * [ranges.box_short[1]]])
    half = (low + (high - low) * size) / 2
    return {
      "platform": platform,
      "sink": _between(ranges.sink, row),
      "ahead": nearest(platform, turn) + _between(ranges.ahead, row),
      "aside": _between(ranges.aside, row),
      "turn": turn,
      "side": torch.where(torch.rand_like(row) < ranges.left_share, 1.0, -1.0),
      "box_half": half[:, 0],
      "box_mass": _between(ranges.box_mass, row),
      "others_half": half[:, 1:],
      "crate_friction": _between(ranges.crate_friction, row),
      **self.ramp.at_rest(row),
      **self.orders.at_rest(row),
    }

  def draw_poses(
    self, env: ManagerBasedRlEnv, layout: Values, ranges: StationRanges
  ) -> Values:
    place, turn = _on_ramp(layout, layout["ramp_at"])
    origin, heading = origin_of(layout)
    place, turn = origin + quat_apply(heading, place), quat_mul(heading, turn)
    halves = torch.cat([layout["box_half"][:, None], layout["others_half"]], 1)
    lying = _lay_boxes(halves, layout["crate_friction"], ranges)
    return {
      name: torch.cat([place + quat_apply(turn, at), quat_mul(turn, quat)], 1)
      for name, (at, quat) in zip(("box", *self.boxes), lying, strict=True)
    }

  def facts(self, layout: Values) -> Values:
    below = torch.full_like(layout["side"], list(self.crates).index("station_goal"))
    return {
      "box_half": layout["box_half"],
      "box_mass": layout["box_mass"],
      "crate": below.long(),
      "crate_stands_at": _M.order_crates.bottom_z - layout["platform"],
    }

  def landmarks(self, layout: Values) -> dict[str, Landmark]:
    return {"mecalux_pick_station": (origin_of(layout)[0], layout["turn"])}

  def movers(self, env: ManagerBasedRlEnv, layout: Values) -> dict[str, Addresses]:
    """The crates are where the layout has them."""
    del layout
    ids = {name: env.scene[name].indexing for name in ("box", *self.boxes)}
    return {
      name: (one.free_joint_q_adr[None], one.free_joint_v_adr[None])
      for name, one in ids.items()
    }

  def put_up(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, layout: Values, poses: Values
  ) -> None:
    origin = origin_of(layout)
    put(env, env_ids, "station", torch.cat(origin, 1))
    for conveyor in self.conveyors:
      now = layout[f"{conveyor.name}_at"]
      carry(env, env_ids, conveyor, origin, layout, now, now)
    model, rows = env.sim.model, env_ids[:, None]
    # The feet have priority over the ground. So they bring how soft it is.
    robot = env.scene["robot"]
    feet = robot.indexing.geom_ids[robot.find_geoms(_FEET)[0]]
    soft = foam_contact(layout["sink"].cpu().numpy())
    for field, values in zip((model.geom_solref, model.geom_solimp), soft, strict=True):
      field[rows, feet] = torch.as_tensor(values).to(field)[:, None]
    crates = (*self.crates, "station_neighbours")
    geoms = torch.cat([env.scene[name].indexing.geom_ids for name in crates])
    model.geom_friction[rows, geoms, 0] = layout["crate_friction"][:, None]
    beside = env.scene["station_neighbours"]
    last = beside.indexing.geom_ids[beside.find_geoms("eurobox")[0][0]]
    model.geom_pos[env_ids, last, 1] = -3 * _PITCH * layout["side"]
    # The waiting crate is on the other lane. Its long side, x, points to the operator's left.
    station = env.scene["station"]
    waiting = station.indexing.geom_ids[station.find_geoms("crate_waiting.*")[0]]
    other = 2 * abs(_M.waiting_crate.y) * (layout["side"][:, None] < 0)
    usual = env.sim.get_default_field("geom_pos")
    model.geom_pos[rows, waiting, 0] = usual[waiting, 0] + other
    # The robot is always on the simulation's ground. The mat under it goes to its height.
    mat = station.indexing.geom_ids[station.find_geoms("platform_inner_.*")[0]]
    lift = station.indexing.geom_ids[station.find_geoms("platform_lift")[0][0]]
    raised = layout["platform"] - _LOWERED
    model.geom_pos[rows, mat, 2] = usual[mat, 2] + raised[:, None]
    model.geom_pos[env_ids, lift, 2] = _LIFT + raised / 2
    model.geom_size[env_ids, lift, 2] = (raised / 2).clamp(min=0.001)
    halves = [layout["box_half"], *layout["others_half"].unbind(1)]
    for name, half in zip(("box", *self.boxes), halves, strict=True):
      put_box(env, env_ids, name, half, layout["box_mass"], poses[name])

  def events(self) -> dict[str, EventTermCfg]:
    params = {"scenario": self, "conveyors": self.conveyors, "origin": origin_of}
    return {"conveyors": EventTermCfg(func=move_crates, mode="step", params=params)}

  def look_events(self, sensor_name: str) -> dict[str, EventTermCfg]:
    params = {"scenario": self, "sensor_name": sensor_name}
    return {"station_lights": EventTermCfg(func=light_up, mode="reset", params=params)}


def light_up(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  scenario: Scenario,
  sensor_name: str,
) -> None:
  """Reset event: the light at the opening that the robot stands at is on, the others are off."""
  here, camera = places(env), env.scene[sensor_name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = here.in_scenario(scenario, env_ids)
  if len(env_ids) == 0:
    return
  lights, on, off = (
    camera.find_materials(f"station/station_light_{which}")
    for which in ("[1-6]", "on", "off")
  )
  opening = torch.where(here.layout_of(env_ids)["side"] > 0, 3, 4)[:, None]
  lit = opening == torch.tensor(LIGHTS, device=env.device)
  camera.set_materials(env_ids, lights, torch.where(lit, on, off))


def origin_of(layout: Values) -> tuple[torch.Tensor, torch.Tensor]:
  """Where the station's own origin is, (n, 3) and (n, 4) from the robot's."""
  turn, zero = layout["turn"], torch.zeros_like(layout["turn"])
  heading = quat_from_euler_xyz(zero, zero, turn)
  opening = layout["side"] * _PITCH / 2
  place = torch.stack([layout["ahead"], layout["aside"] - opening, zero], 1)
  return quat_apply(heading, place) - _up(layout["platform"]), heading


def _on_ramp(layout: Values, gone: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """A crate that has gone so far up the ramp from where it rests: a `Way`."""
  rest, turn = crate_places()["full"]
  up = gone.clamp(max=_EDGE)
  back = gone - up
  x = rest[0] + math.cos(_TILT) * up + back
  z = rest[2] + math.sin(_TILT) * up
  place = torch.stack([x, layout["side"] * abs(rest[1]), z], 1)
  # It tips smoothly while its middle passes the edge.
  share = ((gone - _EDGE) / _TIPPING / 2 + 0.5).clamp(0, 1)
  level = share * share * (3 - 2 * share) * _TILT
  zero = torch.zeros_like(level)
  tip = quat_from_euler_xyz(zero, level, zero)
  return place, quat_mul(tip, _rows(turn, gone))


def _in_order(layout: Values, gone: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """A crate below the robot's opening that has gone so far to the left: a `Way`."""
  place, turn = crate_places()["order_1"]
  opening = layout["side"] * _PITCH / 2 + gone
  at = torch.stack(
    [torch.full_like(gone, place[0]), opening, torch.full_like(gone, place[2])], 1
  )
  return at, _rows(turn, gone)


def _rows(quat, like: torch.Tensor) -> torch.Tensor:
  return like.new_tensor(quat).expand(len(like), 4)


def _lay_boxes(
  halves: torch.Tensor, friction: torch.Tensor, ranges: StationRanges
) -> list[tuple[torch.Tensor, torch.Tensor]]:
  """Where boxes, (n, boxes, 3), lie in the tilted crate, from the middle of its underside: +y
  is down the ramp. A single one lies still wherever the ranges put it. Several lie in cells
  of their own, and slide into place where the floor is slippery."""
  number, boxes, _ = halves.shape
  slides = friction < math.tan(_TILT) + 0.02
  long, wide = _CELLS
  size = halves.new_tensor([INNER_LENGTH / long, INNER_WIDTH / wide])
  cells = torch.rand((number, long * wide), device=halves.device).argsort(1)[:, :boxes]
  lying = []
  for half, cell in zip(halves.unbind(1), cells.unbind(1), strict=True):
    quarters = torch.randint(4, friction.shape, device=friction.device) * math.pi / 2
    anyhow = 2 * math.pi * torch.rand_like(friction)
    turn = torch.where(slides, quarters, anyhow)
    cos, sin = turn.cos().abs(), turn.sin().abs()
    along = half[:, 0] * cos + half[:, 1] * sin
    down = half[:, 0] * sin + half[:, 1] * cos
    if boxes == 1:
      lowest = INNER_WIDTH / 2 - down - _GAP
      up = torch.where(slides, 0.0, _between(ranges.box_up, friction))
      y = torch.maximum(lowest - up, -lowest)
      room = INNER_LENGTH / 2 - along - _GAP
      x = _between(ranges.box_along, friction)
      x = torch.minimum(torch.maximum(x, -room), room)
    else:
      row = torch.stack([cell % long, cell // long], 1)
      middle = (row + 0.5) * size - size.new_tensor([INNER_LENGTH, INNER_WIDTH]) / 2
      spare = (size / 2 - torch.stack([along, down], 1) - _GAP).clamp(min=0)
      x, y = (middle + spare * (2 * torch.rand_like(spare) - 1)).unbind(1)
    zero = torch.zeros_like(turn)
    place = torch.stack([x, y, FLOOR + half[:, 2]], 1)
    lying.append((place, quat_from_euler_xyz(zero, zero, turn)))
  return lying


def _up(height: torch.Tensor) -> torch.Tensor:
  zero = torch.zeros_like(height)
  return torch.stack([zero, zero, height], 1)


def _between(limits: tuple[float, float], like: torch.Tensor) -> torch.Tensor:
  low, high = limits
  return low + (high - low) * torch.rand_like(like)
