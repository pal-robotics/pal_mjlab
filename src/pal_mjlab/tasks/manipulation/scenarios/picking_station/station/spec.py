"""The picking station for MuJoCo: what is seen of it, what is touched, and its crates.

    from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.spec import station_spec
    spec = station_spec()  # as measured, with all eight crates
    spec = station_spec(platform_raise=0.05, crates=("waiting",), lit=(3,))

Bodies, all without joints, each with its own frame:

  station          the origin of the shared frame, on the floor
    ramp           the lower edge of the ramp in the middle; x up the ramp, z off it
    screen         its middle; x to the operator's right, y up, z towards the operator
    platform_outer, platform_inner   on the floor; the inner one goes up and down
    crate_full, crate_waiting, crate_order_1 ... 6   the middle of each one's underside

Places with a name, each both a frame to attach something to while the scene is built,
and a site to find it by when it runs. They are there whether or not a crate is:

  place_full, place_waiting, place_order_1 ... 6   where each crate stands
  robot_1 ... robot_6   Kangaroo's origin before each opening, on the platform, x ahead

Geoms to see are in group 2 and touch nothing. Geoms to touch are boxes and capsules in
group 3, and their names end in "_collision". Openings, lights and places count from the
operator's left.
"""

import json
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from pal_mjlab.photoreal.materials import add_texture
from pal_mjlab.tasks.manipulation.eurobox.shape import crate_mesh, sheet
from pal_mjlab.tasks.manipulation.eurobox.spec import add_materials, collision_boxes
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.foam import (
  KANGAROO,
  Sole,
  foam_contact,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.geometry import (
  frame,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.measures import (
  measures,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.shape import (
  RAMP_BELT,
  RAMP_SHEET,
  base_profile,
  opening_middles,
  rail_frame,
  ramp_profile,
  ramp_stops,
  screen_frame,
  slope_frame,
)

ASSETS = Path(__file__).resolve().parent.parent / "assets"
BRIGHTEST = 2.2
"""As in `bake`."""
CRATES = ("full", "waiting", *(f"order_{k}" for k in range(1, 7)))
CRATE_HEIGHT = 0.24
_STRETCHED = (0.25, 0.42)
"""Between these heights the bodywork is all upright, so that is where another height of
the counter makes it longer or shorter. Everything above moves as one."""
LIGHTS = (1, 2, 3, 4, 5, 6)
FRICTION = {
  "wood": 0.4,
  "metal": 0.3,
  "foam": 0.6,
  "rubber": 0.9,
  "plastic": 0.3,
  "pads": 0.6,
}
"""Nobody measured any of it. That of the foam is what Kangaroo's feet had before."""
_SINK = 0.0002
FOAM_PRIORITY = 2
"""Over the 1 of feet, grippers and crates."""
_ROLE = mujoco.mjtTextureRole
_TYPE = mujoco.mjtGeom


def station_spec(
  counter_height: float | None = None,
  platform_raise: float = 0.0,
  crates: tuple[str, ...] = CRATES,
  touch: bool = True,
  rim_depth: float | None = None,
  robot_ahead: float | None = None,
  friction: dict[str, float] | None = None,
  lit: tuple[int, ...] = LIGHTS,
  platform_sink: float | None = None,
  sole: Sole = KANGAROO,
  timestep: float = 0.005,
) -> mujoco.MjSpec:
  """The station, standing on the floor in the shared frame.

  Everything that is None is as in measurements.yaml, which also says how uncertain it
  is.

  Args:
    counter_height: of the wood over the floor, metres. The crates, the rail and all
      above go with it, the platform stays.
    platform_raise: how far the inner part of the platform is over the outer one,
      metres. Photo 8 shows 0.097. To vary it for each robot, move the body
      "platform_inner".
    crates: which of `CRATES` stand in their places. They do not move.
    touch: whether anything can be touched.
    rim_depth: from the top of the wood down to the rims of the crates below it, metres.
    robot_ahead: from the robot's origin to the front edge of the counter, metres.
    friction: other values than those of `FRICTION`, all of which are guesses.
    lit: which of the six lights are on.
    platform_sink: how far a sole with 40 kg on it sinks into the platform, metres, up
      to 0.006. It decides the contact with the feet, whatever they bring themselves.
    sole: whose sole that is.
    timestep: of the physics, seconds.
  """
  m = measures()
  lift = 0.0 if counter_height is None else counter_height - m.counter.height
  if not -0.12 <= lift <= 0.3:
    raise ValueError(f"no counter can be {counter_height} m high here")
  if not 0 <= platform_raise <= 0.2:
    raise ValueError(f"the platform goes up by 0 to 0.2 m, not {platform_raise}")
  if unknown := {*crates} - {*CRATES}:
    raise ValueError(f"there are no crates {sorted(unknown)}, only {CRATES}")
  if unknown := {*(friction or {})} - {*FRICTION}:
    raise ValueError(f"nothing here is made of {sorted(unknown)}, only {[*FRICTION]}")
  slides = FRICTION | (friction or {})
  spec = mujoco.MjSpec()
  spec.modelname = "picking_station"
  root = spec.worldbody.add_body(name="station")
  frames = body_frames(lift, platform_raise)
  bodies = {"bodywork": root}
  for name, (turn, at) in frames.items():
    bodies[name] = root.add_body(name=name, pos=at, quat=_quat(turn))
  _add_station_materials(spec, lit)
  _add_visuals(spec, bodies, frames, lift)
  if touch:
    sink = m.platform.sink if platform_sink is None else platform_sink
    foam = foam_contact(sink, sole, timestep)
    _add_touch(bodies, frames, lift, platform_raise, slides, foam)
  places = crate_places(lift, rim_depth)
  _add_places(root, bodies["platform_inner"], places, robot_ahead)
  if crates:
    _add_crates(spec, root, crates, places, touch, slides["plastic"])
  return spec


def body_frames(
  lift: float = 0.0, platform_raise: float = 0.0
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """The turn and the place of every body that is not a crate."""
  m = measures()
  up = np.array([0, 0, lift])
  ramp, ramp_at = slope_frame(m)
  screen, screen_at = screen_frame(m)
  return {
    "ramp": (ramp, ramp_at + up),
    "screen": (screen, screen_at + up),
    "platform_outer": (np.eye(3), np.zeros(3)),
    "platform_inner": (np.eye(3), np.array([0, 0, platform_raise])),
  }


def crate_places(
  lift: float = 0.0, rim_depth: float | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Where each crate stands: the middle of its underside, and its quaternion.

  A crate is that of `pal_mjlab`'s eurobox: 600 mm along its own x, 400 mm along y.
  """
  m = measures()
  turn, origin = slope_frame(m)
  # As far up the ramp as in the photos, and on the belts.
  along = (
    m.full_crate.x - origin[0] + RAMP_BELT * np.sin(np.radians(m.slope.angle))
  ) / turn[0, 0]
  across = frame(
    (0, 1, 0), (-1, 0, 0)
  )  # its long side along y, a long side to the operator
  up = np.array([0, 0, lift])
  full = (
    origin
    + along * turn[:, 0]
    + (RAMP_BELT + _SINK) * turn[:, 2]
    + (0, m.full_crate.y, 0)
    + up
  )
  waiting = (
    np.array(
      [
        m.waiting_crate.front_x + 0.2,
        m.waiting_crate.y,
        m.waiting_crate.bottom_z + _SINK,
      ]
    )
    + up
  )
  places = {"full": (full, _quat(turn @ across)), "waiting": (waiting, _quat(across))}
  low = m.order_crates.bottom_z
  if rim_depth is not None:
    if not m.counter.thickness < rim_depth < 0.15:
      raise ValueError(f"no rim can be {rim_depth} m under the top of the wood")
    low += m.counter.height - rim_depth - m.order_crates.rim_z
  for k, y in enumerate(opening_middles(), 1):
    at = np.array([m.order_crates.front_x + 0.3, y, low]) + up
    places[f"order_{k}"] = (at, np.array([1.0, 0, 0, 0]))
  return places


def touch_shapes(m) -> list[tuple]:
  """Name, body, shape, middle, turn, half sizes and what it is made of (see
  `FRICTION`), in the shared frame."""
  shapes = []

  def box(name, low, high, made="metal", body="bodywork"):
    low, high = np.asarray(low, float), np.asarray(high, float)
    shapes.append(
      (
        name,
        body,
        _TYPE.mjGEOM_BOX,
        (low + high) / 2,
        np.eye(3),
        (high - low) / 2,
        made,
      )
    )

  def turned_box(name, turn, origin, low, high, made="metal", body="bodywork"):
    """A box between two corners in a frame of its own."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    shapes.append(
      (
        name,
        body,
        _TYPE.mjGEOM_BOX,
        origin + turn @ ((low + high) / 2),
        turn,
        (high - low) / 2,
        made,
      )
    )

  def capsule(name, a, b, radius, made="metal", body="bodywork"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    way = (b - a) / np.linalg.norm(b - a)
    side = np.cross(way, (0, 0, 1)) if abs(way[2]) < 0.9 else np.array([1.0, 0, 0])
    turn = frame(
      np.cross(side, way) / np.linalg.norm(np.cross(side, way)),
      side / np.linalg.norm(side),
    )
    turn = np.stack([turn[:, 1], np.cross(way, turn[:, 1]), way], 1)
    half = np.linalg.norm(b - a) / 2
    shapes.append(
      (
        name,
        body,
        _TYPE.mjGEOM_CAPSULE,
        (a + b) / 2,
        turn,
        np.array([radius, half, 0]),
        made,
      )
    )

  c, o, f, s, b, u = m.counter, m.openings, m.front, m.slope, m.main_body, m.upper_body
  half, top, low = c.length / 2, c.height, c.height - c.thickness
  middles, wide = opening_middles(), o.width / 2
  square = half - c.end_radius  # from here on the ends are round

  # The wood: a strip before the openings, one behind, what is between them, and the
  # ends.
  box("counter_front", (0, -square, low), (o.front_x, square, top), "wood")
  box("counter_back", (o.back_x, -half, low), (c.depth, half, top), "wood")
  for k, (left, right) in enumerate(zip(middles, middles[1:], strict=False), 1):
    box(
      f"counter_between_{k}",
      (o.front_x, right + wide, low),
      (o.back_x, left - wide, top),
      "wood",
    )
  radius, pieces = c.end_radius, 5
  step = np.pi / 2 / pieces
  reach = (
    radius * (1 + np.cos(step / 2)) / 2
  )  # half inside the round edge, half outside
  for side, name in ((1, "left"), (-1, "right")):
    edge = middles[0] + wide
    box(
      f"counter_end_{name}",
      (radius, min(side * edge, side * half), low),
      (o.back_x, max(side * edge, side * half), top),
      "wood",
    )
    box(
      f"counter_corner_{name}",
      (o.front_x, min(side * edge, side * square), low),
      (radius, max(side * edge, side * square), top),
      "wood",
    )
    for k in range(pieces):
      a = (k + 0.5) * step
      out = np.array([-np.cos(a), side * np.sin(a), 0])
      turn = frame(out, np.cross((0, 0, 1), out))
      for what, z0, z1, off, made in (
        ("wood", low, top, 0.0, "wood"),
        ("wall", f.panel_bottom_z, low, 0.005, "metal"),
      ):
        turned_box(
          f"counter_round_{what}_{name}_{k + 1}",
          turn,
          np.array([radius, side * square, 0]),
          (0.0, -reach * np.tan(step / 2), z0),
          (reach - off, reach * np.tan(step / 2), z1),
          made,
        )
    at = np.array([c.stop_button_x, side * c.stop_button_y, top])
    capsule(f"stop_{name}", at + (0, 0, 0.005), at + (0, 0, 0.026), 0.0195)

  # Below: panels, pads for the knees, the blue base in flat pieces, and the ends.
  box(
    "front_panels",
    (f.panel_x, -square, f.panel_bottom_z),
    (f.panel_x + 0.02, square, low),
  )
  for k, (left, right) in enumerate(
    zip(f.panel_seams_y, f.panel_seams_y[1:], strict=False), 1
  ):
    y = (left + right) / 2
    box(
      f"knee_pad_{k}",
      (f.panel_x - f.pad_thickness, y - f.pad_width / 2, f.pad_bottom_z),
      (f.panel_x, y + f.pad_width / 2, f.pad_top_z),
      "pads",
    )
  curve = base_profile(m, 61)[[0, 10, 19, 28, 38, 60]]
  for k, (p, q) in enumerate(zip(curve, curve[1:], strict=False), 1):
    down = np.array([q[0] - p[0], 0, q[1] - p[1]])
    long = np.linalg.norm(down)
    turn = frame((0, 1, 0), down / long)  # the third axis points out of the base
    turned_box(
      f"base_{k}",
      turn,
      np.array([p[0], 0, p[1]]),
      (-square, 0, -0.03),
      (square, long, 0.001),
    )
  box(
    "base", (f.base_x, -half + 0.005, 0), (f.base_x + 0.05, half - 0.005, curve[-1, 1])
  )
  for side, name in ((1, "left"), (-1, "right")):
    box(
      f"counter_side_{name}",
      (radius, min(side * (half - 0.03), side * (half - 0.005)), 0.015),
      (b.front_x, max(side * (half - 0.03), side * (half - 0.005)), low),
    )

  # Behind the counter: a strip of grey metal, the slanted wood, and the ramp between.
  length = m.overall.length / 2
  turn, origin = slope_frame(m)
  run = np.hypot(s.high_x - s.low_x, s.high_z - s.low_z)
  box("body_strip", (b.front_x, -half, low), (b.front_x + 0.02, half, s.low_z - 0.006))
  for side, name in ((1, "left"), (-1, "right")):
    y0, y1 = sorted((side * s.inner_y, side * length))
    turned_box(
      f"slope_{name}", turn, origin, (0.003, y0, -0.03), (run, y1, -0.001), "wood"
    )
    z0, z1 = sorted((side * half, side * length))
    box(f"body_{name}", (b.front_x, z0, 0.015), (b.front_x + 0.10, z1, s.low_z - 0.006))
    box(
      f"body_side_{name}",
      (b.front_x + b.corner_radius, min(side * (length - 0.03), side * length), 0.015),
      (m.overall.back_x, max(side * (length - 0.03), side * length), s.low_z - 0.006),
    )
    box(f"upper_{name}", (u.front_x, y0, u.bottom_z), (m.overall.back_x, y1, u.top_z))
  box(
    "upper_beam",
    (u.front_x, -s.inner_y, u.mouth_top_z),
    (u.front_x + 0.03, s.inner_y, u.top_z),
  )
  line = ramp_profile(m, 0.0, 5)
  bend = np.linalg.norm(line[1] - line[0])
  start = np.array([line[0, 0], 0, line[0, 1]])
  sheet_wide, r = s.inner_y - 0.001, m.ramp
  turned_box(
    "ramp_sheet",
    turn,
    start,
    (0, -sheet_wide, -0.03),
    (bend, sheet_wide, RAMP_SHEET),
    "metal",
    "ramp",
  )
  for k, y in enumerate(r.belts_y, 1):
    turned_box(
      f"ramp_belt_{k}",
      turn,
      start,
      (0, y - 0.0045, 0),
      (bend, y + 0.0045, RAMP_BELT),
      "pads",
      "ramp",
    )
  level = m.waiting_crate.bottom_z
  box(
    "ramp_top",
    (line[-1, 0] - 0.03, -sheet_wide, level - 0.03),
    (line[-1, 0], sheet_wide, level - RAMP_BELT + RAMP_SHEET),
    "metal",
    "ramp",
  )
  box(
    "rollers",
    (line[-1, 0], -0.9, level - 0.05),
    (m.overall.back_x - 0.12, 0.9, level),
    "metal",
  )
  for k, (a, z) in enumerate(ramp_stops(m), 1):
    box(f"ramp_stop_{k}", a, z, "rubber", "ramp")

  # The rail and its trim, which hands reach over.
  rail, rail_at, rail_wide = rail_frame(m)
  t = m.rail
  turned_box(
    "rail",
    rail,
    rail_at,
    (-t.half_length, 0, -0.014),
    (t.half_length, rail_wide, 0.0010),
  )
  x0, x1, z0 = t.trim_x, t.trim_x + 0.019, t.high_edge[1] - 0.010
  box(
    "trim",
    (x0, -t.trim_half_length_top, z0),
    (x1, t.trim_half_length_top, t.trim_top_z),
  )
  end_top = s.low_z + 0.013
  for side, name in ((1, "left"), (-1, "right")):
    p = np.array([0, side * t.trim_half_length_top, t.trim_top_z])
    q = np.array([0, side * t.trim_half_length, end_top])
    way = (q - p) / np.linalg.norm(q - p)
    turn_ = frame((1, 0, 0), way)
    under = -0.02 if turn_[2, 2] > 0 else 0.02
    turned_box(
      f"trim_end_{name}",
      turn_,
      p,
      (x0, 0, min(0, under)),
      (x1, np.linalg.norm(q - p), max(0, under)),
    )

  # The screen and its arms.
  screen, screen_at = screen_frame(m)
  w, h = m.screen.width / 2, m.screen.height / 2
  turned_box(
    "screen", screen, screen_at, (-w, -h, -0.048), (w, h, 0.0006), "plastic", "screen"
  )
  for side, name in ((1, "left"), (-1, "right")):
    y = m.screen.centre[1] + side * 0.325
    capsule(
      f"screen_arm_{name}",
      (1.55, y, u.top_z + 0.03),
      (0.70, y, 2.03),
      0.02,
      "metal",
      "screen",
    )

  # What the operator stands on.
  p = m.platform
  high = p.height_low
  box(
    "platform_front",
    (p.outer_front_x, -p.outer_half_length, 0),
    (p.inner_front_x - 0.006, p.outer_half_length, high),
    "foam",
    "platform_outer",
  )
  for side, name in ((1, "left"), (-1, "right")):
    y0, y1 = sorted((side * (p.inner_half_length + 0.006), side * p.outer_half_length))
    box(
      f"platform_{name}",
      (p.inner_front_x - 0.006, y0, 0),
      (p.outer_back_x, y1, high),
      "foam",
      "platform_outer",
    )
  box(
    "platform_inner",
    (p.inner_front_x, -p.inner_half_length, 0.03),
    (p.inner_back_x, p.inner_half_length, high),
    "foam",
    "platform_inner",
  )
  return shapes


def _add_touch(bodies, frames, lift, platform_raise, slides, foam) -> None:
  for name, body, shape, at, turn, size, made in touch_shapes(measures()):
    back, origin = frames.get(body, (np.eye(3), np.zeros(3)))
    if body == "platform_inner":
      at = at + (0, 0, platform_raise)
    elif body != "platform_outer":
      at, size = _lifted(at, turn, size, lift)
    geom = bodies[body].add_geom(
      name=f"{name}_collision",
      type=shape,
      pos=back.T @ (at - origin),
      quat=_quat(back.T @ turn),
      size=size,
      group=3,
      mass=0,
      friction=[slides[made], 0.005, 0.0001],
      rgba=[0.9, 0.5, 0.1, 0.4],
    )
    if made == "foam":
      geom.priority = FOAM_PRIORITY
      geom.solref, geom.solimp = foam


def _add_places(root, platform, places, robot_ahead) -> None:
  m = measures()

  def name_place(body, name, at, quat) -> None:
    body.add_frame(name=name, pos=at, quat=quat)
    body.add_site(name=name, pos=at, quat=quat, group=4, size=[0.01, 0.01, 0.01])

  for name, (at, quat) in places.items():
    name_place(root, f"place_{name}", at, quat)
  ahead = m.robot.ahead if robot_ahead is None else robot_ahead
  for k, y in enumerate(opening_middles(), 1):
    at = np.array([-ahead, y, m.platform.height_low])
    name_place(platform, f"robot_{k}", at, np.array([1.0, 0, 0, 0]))


def _stretch(z, lift: float) -> np.ndarray:
  low, high = _STRETCHED
  return z + lift * np.clip((np.asarray(z, float) - low) / (high - low), 0, 1)


def _lifted(at, turn, size, lift):
  """A shape with the counter at another height: moved, or longer if it stands on the
  floor."""
  if lift == 0:
    return at, size
  if np.allclose(turn, np.eye(3)):
    z0, z1 = _stretch(np.array([at[2] - size[2], at[2] + size[2]]), lift)
    return np.array([at[0], at[1], (z0 + z1) / 2]), np.array(
      [size[0], size[1], (z1 - z0) / 2]
    )
  return at + (0, 0, lift), size


@lru_cache
def _meshes() -> tuple[dict, dict[str, np.ndarray]]:
  with np.load(ASSETS / "station.npz") as arrays:
    return json.loads((ASSETS / "station.json").read_text()), dict(arrays)


@lru_cache
def _picture(name: str) -> np.ndarray:
  return np.asarray(Image.open(ASSETS / f"{name}.png").convert("RGB"))


def _add_station_materials(spec: mujoco.MjSpec, lit: tuple[int, ...]) -> None:
  for name in (
    "station_colour",
    "station_glow",
    "light_colour",
    "light_glow",
    "light_off",
  ):
    add_texture(spec, name, _picture(name), colour=True)
  for name in ("station_orm", "light_orm"):
    add_texture(spec, name, _picture(name))
  add_texture(spec, "light_dark", np.zeros((4, 4, 3), np.uint8), colour=True)

  def add(
    name: str, colour: str, orm: str, glow: str | None = None, metallic=0.0
  ) -> None:
    material = spec.add_material(
      name=name, rgba=[1, 1, 1, 1], roughness=1, metallic=metallic, specular=0.5
    )
    material.textures[_ROLE.mjTEXROLE_RGB] = colour
    material.textures[_ROLE.mjTEXROLE_ORM] = orm
    if glow:
      material.emission = BRIGHTEST
      material.textures[_ROLE.mjTEXROLE_EMISSIVE] = glow

  for name in ("wood", "grey", "blue", "platform", "details"):
    metallic = float(
      name in ("platform", "details")
    )  # as the texture says, place by place
    add(f"station_{name}", "station_colour", "station_orm", metallic=metallic)
  add("station_glow", "station_colour", "station_orm", "station_glow")
  # Every light wears a material of its own. The last two are what they can be made
  # like.
  on, off = ("light_colour", "light_glow"), ("light_off", "light_dark")
  shows = {f"station_light_{k}": on if k in lit else off for k in LIGHTS}
  shows |= {"station_light_on": on, "station_light_off": off}
  for name, (colour, glow) in shows.items():
    add(name, colour, "light_orm", glow)


def _add_visuals(spec, bodies, frames, lift) -> None:
  about, arrays = _meshes()
  for key, entry in about.items():
    body = entry["body"]
    points = arrays[f"{key}/points"].astype(float)
    turn, _ = frames.get(body, (np.eye(3), None))
    if body == "bodywork":
      points[:, 2] = _stretch(points[:, 2], lift)
    elif body in ("ramp", "screen"):
      points = (points - body_frames()[body][1]) @ turn
    mesh = spec.add_mesh(name=f"station_{key}")
    mesh.uservert = points.ravel()
    mesh.userface = arrays[f"{key}/points_faces"].ravel()
    mesh.usernormal = (arrays[f"{key}/normals"].astype(float) @ turn).ravel()
    mesh.userfacenormal = arrays[f"{key}/normals_faces"].ravel()
    mesh.usertexcoord = arrays[f"{key}/places"].ravel()
    mesh.userfacetexcoord = arrays[f"{key}/places_faces"].ravel()
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    bodies[body].add_geom(
      name=key,
      type=_TYPE.mjGEOM_MESH,
      meshname=mesh.name,
      material=f"station_{entry['material']}",
      group=2,
      mass=0,
      contype=0,
      conaffinity=0,
    )


def _add_crates(spec, root, crates, places, touch, friction) -> None:
  """Crates of `pal_mjlab`'s eurobox, which share one mesh and their textures."""
  add_materials(spec, CRATE_HEIGHT, "ribbed")
  dim = spec.add_material(
    name="plastic_under", rgba=[0.6, 0.6, 0.6, 1], roughness=1, metallic=0
  )
  for role in (_ROLE.mjTEXROLE_RGB, _ROLE.mjTEXROLE_NORMAL, _ROLE.mjTEXROLE_ORM):
    dim.textures[role] = spec.material("plastic").textures[role]
  shape, size = crate_mesh(CRATE_HEIGHT, "ribbed"), sheet(CRATE_HEIGHT, "ribbed").size
  mesh = spec.add_mesh(name="crate")
  mesh.uservert, mesh.userface = shape.points.ravel(), shape.faces.ravel()
  mesh.usernormal, mesh.userfacenormal = (
    shape.normals.ravel(),
    shape.normal_faces.ravel(),
  )
  mesh.usertexcoord, mesh.userfacetexcoord = (
    (shape.places / size).ravel(),
    shape.place_faces.ravel(),
  )
  mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  add_sticker(spec)
  for name in crates:
    at, quat = places[name]
    body = root.add_body(name=f"crate_{name}", pos=at, quat=quat)
    order = name.startswith("order")
    body.add_geom(
      name=f"crate_{name}",
      type=_TYPE.mjGEOM_MESH,
      meshname="crate",
      material="plastic_under" if order else "plastic",
      group=2,
      mass=0,
      contype=0,
      conaffinity=0,
    )
    if not order:
      body.add_geom(
        name=f"crate_{name}_sticker",
        type=_TYPE.mjGEOM_MESH,
        meshname="crate_sticker",
        material="crate_sticker",
        group=2,
        mass=0,
        contype=0,
        conaffinity=0,
      )
    if touch:
      for part, low, high in collision_boxes(CRATE_HEIGHT, "ribbed"):
        body.add_geom(
          name=f"crate_{name}_{part}_collision",
          type=_TYPE.mjGEOM_BOX,
          pos=(low + high) / 2,
          size=(high - low) / 2,
          group=3,
          mass=0,
          priority=1,
          friction=[friction, 0.005, 0.0001],
        )


def add_sticker(spec) -> None:
  """The label with a bar code that crates of goods have in the middle of a long
  side."""
  add_texture(spec, "crate_sticker", _picture("sticker"), colour=True)
  material = spec.add_material(
    name="crate_sticker", rgba=[1, 1, 1, 1], roughness=0.6, metallic=0
  )
  material.textures[_ROLE.mjTEXROLE_RGB] = "crate_sticker"
  w, h, z = 0.043, 0.054, 0.110
  y = np.array([0.1995, 0.1993])
  mesh = spec.add_mesh(name="crate_sticker")
  front = [(w, y[0], z - h), (-w, y[0], z - h), (-w, y[0], z + h), (w, y[0], z + h)]
  back = [(x, y[1], up) for x, _, up in front]
  mesh.uservert = np.array(front + back).ravel()
  mesh.userface = np.array([0, 1, 2, 0, 2, 3, 6, 5, 4, 7, 6, 4], dtype=np.int32)
  mesh.usertexcoord = np.array(
    [(0, 1), (1, 1), (1, 0), (0, 0)] * 2, dtype=float
  ).ravel()
  mesh.userfacetexcoord = mesh.userface
  mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL


def _quat(turn: np.ndarray) -> np.ndarray:
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, np.asarray(turn, float).ravel())
  return quat
