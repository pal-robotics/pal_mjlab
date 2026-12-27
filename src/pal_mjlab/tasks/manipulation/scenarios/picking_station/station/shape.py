"""The shape of the picking station, as parts that each have one material.

Everything is in the shared frame: metres, z up, origin on the floor below the middle of
the counter's front edge, +x into the station, +y to the operator's left. Sizes come
from measurements.yaml. What is written here as a number is smaller than what the photos
resolve, and was judged by eye in them, give or take a fifth.
"""

from typing import NamedTuple

import numpy as np

from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.geometry import (
  UPRIGHT_X,
  UPRIGHT_Y,
  Mesh,
  box_outline,
  circle,
  frame,
  join,
  moved,
  prism,
  rounded,
  sheet,
  tube,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.logo import (
  logo_outlines,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.measures import (
  measures,
)

GAP = 0.004
"""Between the metal sheets of the bodywork."""
OPERATOR = frame((0, -1, 0), (0, 0, 1))
"""Outlines as the operator sees them: to the right, up, and towards the operator."""
RIGHT_END = frame((1, 0, 0), (0, 0, 1))
"""Outlines as seen from the station's right end: into the station, up, and outwards."""


class Part(NamedTuple):
  name: str
  material: str
  mesh: Mesh
  body: str = "bodywork"
  """What it moves with: bodywork, ramp, screen, platform_outer or platform_inner."""


def mirrored(mesh: Mesh) -> Mesh:
  """The same on the other side of y = 0."""
  return Mesh(mesh.points * (1, -1, 1), mesh.faces[:, ::-1], mesh.places[:, ::-1])


def both(mesh: Mesh) -> Mesh:
  return join(mesh, mirrored(mesh))


def block(low, high, bevel: float = 0.0, steps: int = 1) -> Mesh:
  """A box between two corners."""
  low, high = np.asarray(low, float), np.asarray(high, float)
  outline = box_outline(low[0], high[0], low[1], high[1])
  return prism(outline, low[2], high[2], top=bevel, bottom=bevel, steps=steps)


def station_parts(fine: bool = False) -> list[Part]:
  """All parts. `fine` is for pictures, otherwise it is for simulation."""
  m = measures()
  around, bevel = (16, 4) if fine else (5, 1)
  parts = [
    *_counter(m, fine, around, bevel),
    *_front(m, fine, around, bevel),
    *_main_body(m, fine, around, bevel),
    *_slope_and_ramp(m, fine, around, bevel),
    *_mouth(m, fine, around),
    *_rail(m, fine, around, bevel),
    *_screen(m, fine, around, bevel),
    *_platform(m, fine, around, bevel),
    *_right_end(m, fine, around, bevel),
    *_logo(m),
  ]
  return parts


def opening_middles() -> np.ndarray:
  """The y of the six openings, from the operator's left to the right."""
  o = measures().openings
  return (np.arange(o.number)[::-1] - (o.number - 1) / 2) * o.pitch


def _counter(m, fine, around, bevel) -> list[Part]:
  c, o = m.counter, m.openings
  half = c.length / 2
  outline = rounded(
    [(0, -half), (c.depth, -half), (c.depth, half), (0, half)],
    [c.end_radius, 0, 0, c.end_radius],
    2 * around,
  )
  holes = [
    box_outline(
      o.front_x,
      o.back_x,
      y - o.width / 2,
      y + o.width / 2,
      o.corner_radius,
      5 if fine else 2,
    )
    for y in opening_middles()
  ]
  top = c.height
  parts = [
    Part(
      "counter",
      "wood",
      prism(outline, top - c.thickness, top, holes, 0.003, 0.003, bevel),
    )
  ]
  joints = [
    block((0.004, y - 0.0006, top), (d, y + 0.0006, top + 1.5e-4))
    for y in (0.5, -0.5)
    for d in [c.depth - 0.002]
  ]
  parts.append(Part("counter_joints", "joint", join(*joints)))

  steps = 32 if fine else 12
  for name, y in (("stop_left", c.stop_button_y), ("stop_right", -c.stop_button_y)):
    at = (c.stop_button_x, y, top)
    plate = prism(circle(0.028, steps), 0, 0.0015)
    stem = prism(circle(0.013, steps), 0.0015, 0.026)
    if fine:
      collar = prism(circle(0.0155, steps), 0.0015, 0.008, top=0.001)
      stem = join(stem, collar)
    head = prism(
      circle(0.02, steps),
      0.026,
      0.045,
      top=0.007 if fine else 0.005,
      bottom=0.002,
      steps=bevel,
    )
    parts += [
      Part(f"{name}_plate", "yellow", moved(plate, by=at)),
      Part(f"{name}_stem", "steel", moved(stem, by=at)),
      Part(f"{name}_head", "red", moved(head, by=at)),
    ]
  return parts


def base_profile(m, count: int) -> np.ndarray:
  """The blue base seen from its end, (count, 2) of x and z, from the front panels
  down."""
  f = m.front
  p = np.array(
    [
      (f.panel_x, f.panel_bottom_z),
      (0.57 * f.base_x, f.panel_bottom_z - 0.071),
      (f.base_x, f.panel_bottom_z - 0.126),
      (f.base_x, f.panel_bottom_z - 0.266),
    ]
  )
  t = np.linspace(0, 1, count)[:, None]
  return (
    (1 - t) ** 3 * p[0]
    + 3 * t * (1 - t) ** 2 * p[1]
    + 3 * t**2 * (1 - t) * p[2]
    + t**3 * p[3]
  )


def _front(m, fine, around, bevel) -> list[Part]:
  f, c = m.front, m.counter
  parts = []
  top, seams = c.height - c.thickness - 0.001, f.panel_seams_y
  panels, pads, glass = [], [], []
  for left, right in zip(seams, seams[1:], strict=False):
    middle = (left + right) / 2
    outline = box_outline(right + GAP / 2, left - GAP / 2, f.panel_bottom_z, top)
    windows = [
      box_outline(
        y - f.window_width / 2,
        y + f.window_width / 2,
        f.window_bottom_z,
        f.window_top_z,
        0.012,
        6 if fine else 2,
      )
      for y in (middle + m.openings.pitch / 2, middle - m.openings.pitch / 2)
    ]
    panels.append(
      prism(outline, f.panel_x, f.panel_x + 0.016, windows, bottom=0.0015, steps=bevel)
    )
    for window in windows:
      pane = prism(window, f.panel_x + 0.007, f.panel_x + 0.010)
      low, wide = window.min(0), np.ptp(window, 0)
      place = (pane.points[pane.faces][..., :2] - low) / wide
      glass.append(
        pane._replace(places=np.stack([1 - place[..., 0], place[..., 1]], -1))
      )
    pad = box_outline(
      middle - f.pad_width / 2,
      middle + f.pad_width / 2,
      f.pad_bottom_z,
      f.pad_top_z,
      0.018,
      6 if fine else 2,
    )
    pads.append(
      prism(
        pad,
        f.panel_x - f.pad_thickness,
        f.panel_x,
        bottom=0.012,
        steps=6 if fine else 2,
      )
    )
  parts += [
    Part("front_panels", "grey", moved(join(*panels), UPRIGHT_X)),
    Part("knee_pads", "pad", moved(join(*pads), UPRIGHT_X)),
    Part("windows", "glass", moved(join(*glass), UPRIGHT_X)),
  ]

  # The rounded ends. Below, they end where the blue base comes out from behind them.
  half, radius = c.length / 2 - 0.005, c.end_radius - 0.005
  inset = f.panel_x
  path = rounded(
    [(inset, -seams[0]), (inset, -half), (c.depth, -half)], [0, radius, 0], 3 * around
  )
  profile = base_profile(m, 60)
  path = _with_x(path, f.base_x)
  low = np.interp(path[:, 0], profile[:, 0], profile[:, 1])
  ahead = path[:, 0] <= f.base_x + 1e-9
  path[0, 1] -= GAP / 2
  wall = join(
    _wall(path[ahead], low[ahead], top),
    _wall(path[np.flatnonzero(ahead)[-1] :], 0.015, top),
  )
  parts.append(Part("counter_ends", "grey", both(wall)))

  rows = np.concatenate([[(f.base_x, 0.0)], base_profile(m, 24 if fine else 7)[::-1]])
  corner = half - radius * (1 - np.sin(np.linspace(0, np.pi / 2, 2 * around + 1)))
  ys = np.unique(np.concatenate([[0], corner]).round(6))
  ys = np.concatenate([-ys[::-1], ys[1:]])[::-1]
  over = np.clip(np.abs(ys) - (half - radius), 0, radius)
  behind = inset + radius - np.sqrt(np.maximum(radius**2 - over**2, 0)) + 0.002
  x = np.maximum(rows[None, :, 0], np.where(over > 0, behind, -1)[:, None])
  grid = np.stack(
    [x, np.broadcast_to(ys[:, None], x.shape), np.broadcast_to(rows[:, 1], x.shape)], -1
  )
  parts.append(Part("base", "blue", sheet(grid)))
  parts.append(
    Part(
      "base_seams",
      "dark",
      join(
        *[
          sheet(
            np.stack(
              [
                np.stack(
                  [rows[:, 0] - 0.0008, np.full(len(rows), y + side), rows[:, 1]], 1
                )
                for side in (0.0025, -0.0025)
              ]
            )
          )
          for y in (1.5, 0.5, -0.5, -1.5)
        ]
      ),
    )
  )

  # What is dark behind all gaps, and the space that the lower crates stand in.
  dark_top = c.height - c.thickness - 0.002
  room = _inside_of_box(
    (0.03, -half + radius, m.order_crates.bottom_z - 0.05),
    (0.80, half - radius, dark_top),
    ["up", "-x"],
  )
  parts.append(Part("under_counter", "interior", room))
  back = sheet(
    np.array(
      [
        [
          (f.panel_x + 0.017, y, z)
          for z in (f.panel_bottom_z - 0.02, f.window_bottom_z - 0.02)
        ]
        for y in (half - radius, radius - half)
      ]
    )
  )
  strips = [
    sheet(
      np.array(
        [
          [(f.panel_x + 0.005, y + side, z) for z in (f.panel_bottom_z, top)]
          for side in (0.01, -0.01)
        ]
      )
    )
    for y in seams
  ]
  parts.append(Part("front_backing", "dark", join(back, *strips)))
  bar_x, bar_z = 0.095, 0.985
  bar = block(
    (bar_x - 0.008, -half + 0.1, bar_z - 0.02),
    (bar_x + 0.008, half - 0.1, bar_z + 0.02),
    0.003,
  )
  parts.append(Part("crate_guide", "aluminium", bar))
  if fine:
    z = m.order_crates.bottom_z - 0.025
    rollers = [
      tube([(0.14, y, z), (0.70, y, z)], 0.025, 20) for y in np.arange(-1.6, 1.61, 0.08)
    ]
    parts.append(Part("order_rollers", "roller", join(*rollers)))
  return parts


def slope_z(m, x) -> np.ndarray:
  """How high the slanted wood is, and the bodywork beside it."""
  s = m.slope
  return np.interp(x, [s.low_x, s.high_x], [s.low_z, s.high_z])


def _main_body(m, fine, around, bevel) -> list[Part]:
  b, u, s = m.main_body, m.upper_body, m.slope
  half, back = m.overall.length / 2, m.overall.back_x
  start = m.counter.length / 2 - 0.006
  rim = 0.014
  front = np.array([(b.front_x, -start), (b.front_x, -(b.seam_y - GAP / 2))])
  corner = rounded(
    [(b.front_x, -(b.seam_y + GAP / 2)), (b.front_x, -half), (back, -half)],
    [0, b.corner_radius, 0],
    3 * around,
  )
  corner = _with_x(corner, s.high_x)

  def top(path):
    return slope_z(m, path[:, 0]) - 0.0015 * (path[:, 0] >= s.high_x)

  walls = join(_wall(front, 0.015, top(front)), _wall(corner, 0.015, top(corner)))
  over_counter = _wall(
    np.array([(b.front_x, start), (b.front_x, -start)]),
    m.counter.height - 0.01,
    s.low_z,
  )
  inner = rounded(
    [
      (b.front_x + 0.012, -start),
      (b.front_x + 0.012, -half + 0.012),
      (back, -half + 0.012),
    ],
    [0, b.corner_radius - 0.012, 0],
    around,
  )
  core = _wall(inner, 0.0, slope_z(m, inner[:, 0]) - 0.004)

  # The light edge that frames the slanted wood.
  def edge(path_out, path_in):
    out = np.column_stack([path_out, slope_z(m, path_out[:, 0])])
    into = np.column_stack([path_in, slope_z(m, path_in[:, 0])])
    r = 0.002
    rows = [out, out + (into - out) * r / rim + (0, 0, 0), into, into - (0, 0, 0.005)]
    return sheet(np.stack(rows, 1))

  outer = rounded(
    [(b.front_x, -s.inner_y), (b.front_x, -half), (s.high_x + 0.03, -half)],
    [0, b.corner_radius, 0],
    3 * around,
  )
  within = rounded(
    [
      (b.front_x + rim, -s.inner_y),
      (b.front_x + rim, -half + rim),
      (s.high_x + 0.03, -half + rim),
    ],
    [0, b.corner_radius - rim, 0],
    3 * around,
  )
  rims = edge(outer, within)
  deck = prism(
    rounded(
      [
        (s.high_x + 0.002, -half + 0.001),
        (back, -half + 0.001),
        (back, -s.inner_y),
        (s.high_x + 0.002, -s.inner_y),
      ],
      0,
      1,
    ),
    s.high_z - 0.004,
    s.high_z - 0.0015,
  )

  # The upper body: two long boxes, two end pieces, and a beam over the mouth.
  low, high, lid = u.bottom_z + 0.002, u.top_z - 0.003, u.top_z
  long = prism(box_outline(u.front_x, back, s.inner_y, b.seam_y - GAP / 2), low, high)
  end_outline = rounded(
    [
      (u.front_x, b.seam_y + GAP / 2),
      (back, b.seam_y + GAP / 2),
      (back, half),
      (u.front_x, half),
    ],
    [0, 0, 0, b.corner_radius - 0.005],
    3 * around,
  )
  end = prism(end_outline, low, high)
  beam = block(
    (u.front_x, -s.inner_y + 0.0015, u.mouth_top_z),
    (u.front_x + 0.03, s.inner_y - 0.0015, high),
  )
  core_up = prism(
    box_outline(
      u.front_x + 0.012, back - 0.01, s.inner_y + 0.26, half - b.corner_radius
    ),
    low - 0.02,
    high,
  )

  lids = []
  for y0, y1, r in (
    (-s.inner_y + 0.001, s.inner_y - 0.001, 0),
    (s.inner_y + 0.001, b.seam_y - 0.0015, 0),
    (b.seam_y + 0.0015, half + 0.001, b.corner_radius - 0.005),
  ):
    outline = rounded(
      [(u.front_x - 0.001, y0), (back, y0), (back, y1), (u.front_x - 0.001, y1)],
      [0, 0, 0, r],
      3 * around,
    )
    piece = prism(outline, high, lid, top=0.001, steps=1)
    lids.append(piece if y0 < 0 else both(piece))
  return [
    Part("body_walls", "grey", join(both(walls), over_counter)),
    Part("body_core", "dark", join(both(core), both(core_up))),
    Part("slope_rims", "trim_edge", both(rims)),
    Part("body_deck", "grey", both(deck)),
    Part("upper_body", "grey", join(both(long), both(end), beam)),
    Part("lid", "blue", join(*lids)),
    _back(m),
  ]


def _back(m) -> Part:
  """Grey sheets close the body behind, but for the lanes of the conveyors."""
  half, k = m.overall.length / 2 - 0.004, m.back
  holes = [
    box_outline(y - wide / 2, y + wide / 2, top - 0.12, top + 0.34)
    for y, wide, top in zip(k.lanes_y, k.lanes_width, k.lanes_z, strict=True)
  ]
  outline = box_outline(-half, half, 0.015, m.upper_body.top_z - 0.004)
  plate = prism(outline, m.overall.back_x, m.overall.back_x + 0.003, holes)
  return Part("body_back", "grey", moved(plate, UPRIGHT_X))


def slope_frame(m) -> tuple[np.ndarray, np.ndarray]:
  """A turn from (down to up the slope, y, off the slope), and its origin at the lower
  edge."""
  s = m.slope
  ahead = np.array([s.high_x - s.low_x, 0, s.high_z - s.low_z])
  ahead /= np.linalg.norm(ahead)
  return frame(ahead, (0, 1, 0)), np.array([s.low_x, 0, s.low_z])


RAMP_SHEET, RAMP_BELT = 0.004, 0.012
"""How far the ramp's sheet and its belts lie over the plane of the wood."""


def ramp_profile(m, over: float, count: int) -> np.ndarray:
  """(count, 2) of x and z: up the ramp, and then level with the rollers."""
  turn, origin = slope_frame(m)
  s = m.slope
  a = origin[[0, 2]] + 0.012 * turn[[0, 2], 0] + over * turn[[0, 2], 2]
  bend = np.array(
    [s.high_x - 0.02, slope_z(m, s.high_x - 0.02) + over / np.cos(np.radians(s.angle))]
  )
  level = m.waiting_crate.bottom_z - RAMP_BELT + over
  tangent = (level - bend[1]) / np.tan(np.radians(s.angle))
  corner = np.array([bend[0] + max(tangent, 0.005), level])
  end = np.array([corner[0] + max(tangent, 0.03), level])
  t = np.linspace(0, 1, count)[:, None]
  curve = (1 - t) ** 2 * bend + 2 * t * (1 - t) * corner + t**2 * end
  return np.concatenate([a[None], curve])


def ramp_stops(m) -> list[tuple[np.ndarray, np.ndarray]]:
  """Black blocks at the ramp's lower end that hold the crates: low and high corners.

  They stand between the trim and the front of a tilted crate, which leans over them.
  """
  x = m.rail.trim_x + 0.0195
  return [
    (
      np.array([x, y0, m.slope.low_z - 0.01]),
      np.array([x + 0.0085, y1, m.slope.low_z + 0.066]),
    )
    for y0, y1 in ((-0.135, 0.155), (0.51, 0.655), (-0.655, -0.51))
  ]


def _slope_and_ramp(m, fine, around, bevel) -> list[Part]:
  s, r = m.slope, m.ramp
  half = m.overall.length / 2
  turn, origin = slope_frame(m)
  rim = 0.0145
  length = np.hypot(s.high_x - s.low_x, s.high_z - s.low_z)
  stretch = length / (s.high_x - s.low_x)
  outline = rounded(
    [
      (rim * stretch, -half + rim),
      (length + 0.02, -half + rim),
      (length + 0.02, -s.inner_y),
      (rim * stretch, -s.inner_y),
    ],
    [m.main_body.corner_radius - rim, 0, 0, 0],
    3 * around,
  )
  wood = moved(prism(outline, -0.022, -0.002, top=0.001, steps=1), turn, origin)
  parts = [Part("slope_wood", "wood", both(wood))]

  bend = 10 if fine else 4

  def strip(y0, y1, over, thick=0.0):
    """A sheet up the ramp between two y, y0 > y1. A thick one has sides."""
    line = ramp_profile(m, over, bend)
    ys = [y0, y1] if not thick else [y0, y0, y1, y1]
    drop = [0, 0] if not thick else [thick, 0, 0, thick]
    return sheet(
      np.stack(
        [
          np.column_stack([line[:, 0], np.full(len(line), y), line[:, 1] - d])
          for y, d in zip(ys, drop, strict=True)
        ]
      )
    )

  outer, near = r.belts_y[0], r.belts_y[1]
  edge = s.inner_y - 0.001
  cover = strip(outer, -outer, RAMP_SHEET)
  cover = cover._replace(places=cover.places / cover.places.max((0, 1)))
  parts.append(Part("ramp_sheet", "ramp", cover, "ramp"))
  blue = strip(edge, outer - 0.002, RAMP_SHEET + 0.0006, 0.02)
  parts.append(Part("ramp_edges", "blue", both(blue), "ramp"))
  thick, bands, thin = [], [], []
  for y in (outer, near):  # each belt: orange, dark, and a thin orange line
    thick.append(strip(y + 0.0045, y - 0.0045, RAMP_BELT, 0.009))
    bands.append(strip(y - 0.0045, y - 0.027, RAMP_SHEET + 0.002, 0.002))
    thin.append(strip(y - 0.027, y - 0.030, RAMP_BELT - 0.004, 0.005))
  parts.append(Part("ramp_belts", "belt", both(join(*thick, *thin)), "ramp"))
  parts.append(Part("ramp_bands", "black", both(join(*bands)), "ramp"))

  parts.append(
    Part(
      "ramp_stops",
      "black",
      join(*[block(low, high, 0.002) for low, high in ramp_stops(m)]),
      "ramp",
    )
  )

  if fine:
    screws = []
    for y in (outer, near):
      for d in np.arange(0.05, length - 0.03, 0.095):
        for side in (0.016, -0.045):
          screw = prism(
            circle(0.004, 12), RAMP_SHEET, RAMP_SHEET + 0.002, top=0.001, steps=2
          )
          screws.append(moved(screw, turn, origin + d * turn[:, 0] + (0, y + side, 0)))
    parts.append(Part("ramp_screws", "steel", both(join(*screws)), "ramp"))
    hook = [
      (0.135, -0.33, 0.006),
      (0.09, -0.345, 0.006),
      (0.085, -0.348, 0.006),
      (0.075, -0.342, 0.006),
    ]
    line = tube(np.array(hook), 0.0012, 6)
    parts.append(Part("ramp_scratch", "black", moved(line, turn, origin), "ramp"))
  return parts


def _mouth(m, fine, around) -> list[Part]:
  """The conveyor behind the opening of the upper body."""
  u, s = m.upper_body, m.slope
  top, back = m.waiting_crate.bottom_z, m.overall.back_x
  start = ramp_profile(m, 0, 2)[-1, 0]
  inside = _inside_of_box(
    (start - 0.02, -s.inner_y - 0.25, top - 0.09),
    (back - 0.02, s.inner_y + 0.25, u.mouth_top_z + 0.01),
    ["-x"],
  )
  # Rollers lie along x, so crates come in from the side.
  radius, x0, x1 = 0.025, start + 0.035, back - 0.12
  steps = 24 if fine else 8
  ys = np.arange(-0.864, 0.865, 0.096)
  rollers = [
    tube([(x0, y, top - radius), (x1, y, top - radius)], radius, steps) for y in ys
  ]
  beam = block(
    (start + 0.002, -0.91, top - 0.07), (start + 0.012, 0.91, top - 0.006), 0.001
  )
  guide = block((x1 + 0.01, -0.91, top + 0.03), (x1 + 0.03, 0.91, top + 0.075), 0.004)
  parts = [
    Part("mouth_room", "dark", inside),
    # The grey sheets end a hand's breadth inside.
    Part(
      "mouth_sides",
      "dark",
      both(
        block(
          (u.front_x + 0.045, s.inner_y - 0.0015, s.high_z),
          (back, s.inner_y + 0.001, u.mouth_top_z),
        )
      ),
    ),
    Part("mouth_rollers", "roller", join(*rollers)),
    Part("mouth_beam", "blue", beam),
    Part("mouth_guide", "aluminium", guide),
  ]
  if fine:
    caps = [
      tube([(x0 - 0.006, y, top - radius), (x0 + 0.001, y, top - radius)], 0.017, steps)
      for y in ys
    ]
    posts = [
      block((x1 + 0.012, y - 0.02, top - 0.05), (x1 + 0.028, y + 0.02, top + 0.03))
      for y in np.arange(-0.7, 0.71, 0.35)
    ]
    parts += [
      Part("roller_caps", "brass", join(*caps)),
      Part("guide_posts", "aluminium", join(*posts)),
    ]
  return parts


def rail_frame(m) -> tuple[np.ndarray, np.ndarray, float]:
  """A turn from (to the right, up the rail, towards the operator), its lower edge, its
  width."""
  low, high = np.array(m.rail.low_edge), np.array(m.rail.high_edge)
  up = (high - low) / np.linalg.norm(high - low)
  return (
    frame((0, -1, 0), (up[0], 0, up[1])),
    np.array([low[0], 0, low[1]]),
    float(np.linalg.norm(high - low)),
  )


def _rail(m, fine, around, bevel) -> list[Part]:
  r = m.rail
  # The light grey trim. Its ends come down to the edge of the slanted wood.
  x0, x1, low = r.trim_x, r.trim_x + 0.019, r.high_edge[1] - 0.004
  half, flat = r.trim_half_length, r.trim_half_length_top
  end_top = m.slope.low_z + 0.013
  e = 0.0025

  def section(y, top):
    return np.array(
      [
        (x0, y, low),
        (x0, y, top - e),
        (x0 + e, y, top),
        (x1 - e, y, top),
        (x1, y, top - e),
        (x1, y, low - 0.01),
      ]
    )

  lit = 1.5

  def tall(y):
    return np.interp(abs(y), [flat, half], [r.trim_top_z, end_top])

  middle = [
    section(y, tall(y))
    for y in np.unique([-lit, -flat, *np.linspace(-1.25, 1.25, 6), flat, lit])[::-1]
  ]
  ends = [section(y, tall(y)) for y in np.linspace(lit, half, 3)][::-1]
  rest = sheet(np.stack(middle)[:, 1:])
  tip = join(sheet(np.stack(ends)), _cap(ends[0]))
  parts = [Part("trim", "trim_edge", join(rest, both(tip)))]

  def lit_trim(y0, y1):
    """The front of the trim from y0 to y1, on which a light shines."""
    ys = np.unique([y0, y1, *(y for y in (-flat, flat) if y1 < y < y0)])[::-1]
    grid = np.stack([section(y, tall(y)) for y in ys])[:, :2]
    high = (grid[..., 2] - low) / (r.trim_top_z - low)
    return sheet(grid, places=np.stack([0.5 - grid[..., 1] / (2 * lit), high], -1))

  turn, origin, wide = rail_frame(m)
  gaps, corner = r.gaps_y, 0.014
  ends_y = [
    r.half_length,
    gaps[0] + 0.006,
    gaps[0] - 0.006,
    gaps[1] + 0.006,
    gaps[1] - 0.006,
    -r.half_length,
  ]
  pieces = [
    prism(
      box_outline(-a, -b, 0, wide, corner, 8 if fine else 3),
      -0.014,
      0,
      top=0.0015,
      steps=min(bevel, 3),
    )
    for a, b in zip(ends_y[::2], ends_y[1::2], strict=True)
  ]
  parts.append(Part("rail", "rail_blue", moved(join(*pieces), turn, origin)))
  behind = [
    prism(
      box_outline(-r.half_length + 0.02, r.half_length - 0.02, 0.008, wide),
      -0.022,
      -0.0142,
    )
  ]
  parts.append(Part("rail_back", "black", moved(join(*behind), turn, origin)))

  steps = 48 if fine else 14
  stems = []
  between = [lit, *((2 - k) * r.light_pitch for k in range(5)), -lit]
  up = float(np.linalg.norm(np.array([r.light_x, r.light_z]) - np.array(r.low_edge)))
  for k in range(6):
    y = (2.5 - k) * r.light_pitch
    outer, inner = circle(0.0235, steps, (-y, up)), circle(0.0165, steps, (-y, up))
    ring = prism(outer, 0, 0.0030, [inner], top=0.0008, steps=1)
    disc = prism(inner, 0, 0.0027)
    square = disc.points[disc.faces][..., :2] - (-y, up)
    face = disc._replace(places=square / 0.033 + 0.5)
    parts += [
      Part(f"light_{k + 1}_ring", "ring", moved(ring, turn, origin)),
      Part(f"light_{k + 1}_face", "ring_face", moved(face, turn, origin)),
      Part(f"light_{k + 1}_trim", "trim", lit_trim(between[k], between[k + 1])),
    ]
  buttons = []
  for y in r.two_buttons_y:
    disc = prism(
      circle(0.0148, steps, (-y, up)), 0, 0.006, top=0.0015, steps=min(bevel, 3)
    )
    square = disc.points[disc.faces][..., :2] - (-y, up)
    buttons.append(disc._replace(places=square / 0.0296 + 0.5))
  parts.append(Part("two_buttons", "two_buttons", moved(join(*buttons), turn, origin)))
  if fine:
    for y in (
      r.half_length - 0.02,
      -r.half_length + 0.02,
      gaps[0] + 0.03,
      gaps[1] - 0.03,
      gaps[0] - 0.03,
      gaps[1] + 0.03,
    ):
      stems.append(prism(circle(0.002, 12, (-y, up)), 0, 0.0005, top=0.0002))
    parts.append(Part("rail_screws", "brass", moved(join(*stems), turn, origin)))

  if fine:
    lasers = [
      tube([(0.455, y + 0.012, 1.226), (0.437, y + 0.012, 1.208 + 0.004)], 0.006, 16)
      for y in opening_middles()
    ]
    parts.append(Part("lasers", "black", join(*lasers)))
  return parts


def screen_frame(m) -> tuple[np.ndarray, np.ndarray]:
  a = np.radians(m.screen.tilt)
  return frame((0, -1, 0), (-np.sin(a), 0, np.cos(a))), np.array(m.screen.centre)


SCREEN_PICTURE = (0.698, 0.393)
"""Of a 32 inch screen, metres."""


def _screen(m, fine, around, bevel) -> list[Part]:
  s = m.screen
  turn, centre = screen_frame(m)
  w, h = s.width / 2, s.height / 2
  pw, ph = SCREEN_PICTURE[0] / 2, SCREEN_PICTURE[1] / 2
  housing = prism(
    box_outline(-w, w, -h, h, 0.004, 3 if fine else 1),
    -0.048,
    0,
    top=0.002,
    bottom=0.002,
    steps=min(bevel, 3),
  )
  corners = np.array([[(-pw, -ph), (-pw, ph)], [(pw, -ph), (pw, ph)]])
  picture = sheet(
    np.dstack([corners, np.full((2, 2), 0.0006)]),
    places=(corners / (2 * pw, 2 * ph) + 0.5),
  )
  parts = [
    Part("screen_housing", "screen_housing", moved(housing, turn, centre), "screen"),
    Part("screen_picture", "screen", moved(picture, turn, centre), "screen"),
  ]
  if fine:
    holes = []
    for side in (-1, 1):  # rows of holes along its sides
      for k in np.linspace(-h + 0.03, h - 0.03, 46):
        hole = prism(circle(0.0026, 10), 0, 0.0003)
        holes.append(
          moved(hole, frame((0, 1, 0), (0, 0, side)), (side * (w + 0.0001), k, -0.03))
        )
    parts.append(
      Part("screen_holes", "black", moved(join(*holes), turn, centre), "screen")
    )

  # Two arms of blue sheet metal, cut out in the middle, on the lid.
  lid = m.upper_body.top_z
  y0 = centre[1]
  outline = np.array(
    [
      (1.585, lid),
      (1.585, lid + 0.042),
      (0.622, 2.088),
      (0.672, 1.950),
      (0.70, 1.938),
      (0.968, lid),
    ]
  )
  hole = np.array([(1.335, 1.861), (0.672, 2.024), (0.683, 1.968), (0.985, 1.849)])
  outline = rounded(outline, [0.004, 0.006, 0.006, 0.02, 0.02, 0.02], 4 if fine else 1)
  hole = rounded(hole, [0.012, 0.016, 0.012, 0.03], 5 if fine else 1)
  arm = prism(outline[:, ::-1], -0.002, 0.002, [hole[:, ::-1]], 0.0006, 0.0006)
  arm = moved(arm, UPRIGHT_Y)
  arms = [moved(arm, by=(0, y0 + side * 0.325, 0)) for side in (1, -1)]
  feet = [
    block(
      (0.98, y0 + side * 0.325 - 0.03 * (side > 0), lid),
      (1.585, y0 + side * 0.325 + 0.03 * (side < 0), lid + 0.004),
      0.001,
    )
    for side in (1, -1)
  ]
  flanges = moved(
    join(
      *[
        prism(
          box_outline(side * 0.327 - 0.02, side * 0.327 + 0.02, -0.13, 0.12, 0.004, 2),
          -0.053,
          -0.048,
        )
        for side in (1, -1)
      ],
      prism(box_outline(-0.34, 0.34, -0.03, 0.03), -0.056, -0.053),
    ),
    turn,
    centre,
  )
  parts.append(Part("screen_arms", "rail_blue", join(*arms, *feet, flanges), "screen"))
  if fine:
    bolts = []
    for side in (1, -1):
      for x, z in ((0.672, 2.045), (0.70, 1.958)):
        bolts.append(
          moved(
            prism(circle(0.007, 6), 0, 0.005, top=0.001),
            frame((1, 0, 0), (0, 0, -side)),
            (x - 0.013, y0 + side * 0.327, z),
          )
        )
    parts.append(Part("screen_bolts", "brass", join(*bolts), "screen"))
  return parts


def _platform(m, fine, around, bevel) -> list[Part]:
  p = m.platform
  top = p.height_low
  cap, thick = 0.040, 0.012
  edge = top - 0.0025
  """How high the bright edges are, a little lower than the foam."""
  light = (top - 0.031, top - 0.0165)
  """Between what heights the strip of light is."""

  def stage(x0, x1, half, bottom, body, post: float, hole=None):
    """A slab of foam with bright edges. The hole is the x0, x1 and half length of what
    it leaves out."""
    r = 0.003
    corner = post
    # The foam lies a little over the bright edges, and is round where it ends.
    soft, ledge = 0.006, cap - 0.003
    near, wide = x0 + ledge, half - ledge
    if hole:
      hx0, hx1, hy = hole
      ring = [(near, -wide), (x1, -wide), (x1, -hy), (hx0, -hy)]
      ring += [(x, -y) for x, y in ring[::-1]]
      back = []
    else:
      ring = [(near, -wide), (x1 - ledge, -wide), (x1 - ledge, wide), (near, wide)]
      back = [
        block((x1 - cap, -half + corner, top - thick), (x1, half - corner, edge), r)
      ]
    steps = 6 if fine else 2
    foam = prism(np.array(ring), bottom, top, top=soft, steps=steps)
    if not hole:  # its wear is painted for this one place
      flat = foam.points[foam.faces][..., 1::-1]
      low, high = flat.min((0, 1)), flat.max((0, 1))
      foam = foam._replace(places=(flat - low) / (high - low))
    caps = join(
      block(
        (x0, -half + corner, top - thick),
        (x0 + cap, half - corner, edge),
        r,
        min(bevel, 3),
      ),
      both(
        block(
          (x0 + corner, half - cap, top - thick),
          (x1 - (0 if hole else corner), half, edge),
          r,
          min(bevel, 3),
        )
      ),
      *back,
      # A thin lip under the light.
      block(
        (x0 + 0.001, -half + corner, light[0] - 0.004),
        (x0 + 0.02, half - corner, light[0]),
      ),
      both(
        block(
          (x0 + corner, half - 0.02, light[0] - 0.004), (x1, half - 0.001, light[0])
        )
      ),
    )
    lights = join(
      block(
        (x0 + 0.004, -half + corner, light[0]), (x0 + 0.02, half - corner, light[1])
      ),
      both(
        block(
          (x0 + corner, half - 0.02, light[0]), (x1 - 0.002, half - 0.004, light[1])
        )
      ),
    )
    grooves = join(
      block(
        (x0 + 0.003, -half + corner, light[1]), (x0 + 0.02, half - corner, top - thick)
      ),
      both(
        block(
          (x0 + corner, half - 0.02, light[1]), (x1 - 0.002, half - 0.003, top - thick)
        )
      ),
    )
    skirt = join(
      block(
        (x0 + 0.002, -half + corner, bottom),
        (x0 + 0.02, half - corner, light[0] - 0.004),
      ),
      both(
        block((x0 + corner, half - 0.02, bottom), (x1, half - 0.002, light[0] - 0.004))
      ),
    )
    post_outline = rounded(
      [
        (x0, half - corner),
        (x0 + corner, half - corner),
        (x0 + corner, half),
        (x0, half),
      ],
      [0, 0, 0, corner * 0.6],
      2 * around,
    )
    posts = both(
      prism(post_outline, bottom, edge + 0.0005, top=0.002, steps=min(bevel, 3))
    )
    if not hole:
      rear = prism(
        box_outline(x1 - corner, x1, half - corner, half), bottom, edge - 0.001
      )
      posts = join(posts, both(rear))
    name = body.split("_")[1]
    seams = []
    if hole:  # where two pieces of the mat meet
      cut = block(
        (near + 0.004, hy - 0.001, top), (hx0 - 0.004, hy + 0.001, top + 1e-4)
      )
      seams = [Part(f"{name}_seams", "post", both(cut), body)]
    return [
      Part(f"{name}_foam", "foam" if hole else "foam_worn", foam, body),
      *seams,
      Part(f"{name}_edges", "aluminium", caps, body),
      Part(f"{name}_grooves", "aluminium_dark", grooves, body),
      Part(f"{name}_led", "led", lights, body),
      Part(f"{name}_skirt", "platform_blue", skirt, body),
      Part(f"{name}_posts", "post", posts, body),
    ]

  gap = 0.006
  inner = (p.inner_front_x, p.inner_back_x, p.inner_half_length)
  hole = (inner[0] - gap, None, inner[2] + gap)
  return [
    *stage(
      p.outer_front_x,
      p.outer_back_x,
      p.outer_half_length,
      0.0,
      "platform_outer",
      0.034,
      hole,
    ),
    *stage(*inner, 0.03, "platform_inner", 0.026),
  ]


def _right_end(m, fine, around, bevel) -> list[Part]:
  """The door of the electric cabinet, with its lamps and the main switch."""
  d = m.side_door
  y = -m.overall.length / 2
  (x0, x1), (z0, z1) = d.x, d.z
  steps = 32 if fine else 10

  def on_wall(mesh):
    return moved(mesh, RIGHT_END, (0, y, 0))

  frame_ = box_outline(x0 - 0.004, x1 + 0.004, z0 - 0.004, z1 + 0.004)
  parts = [
    Part("door_gap", "dark", on_wall(prism(frame_, -0.001, 0.0006))),
    Part(
      "door",
      "grey",
      on_wall(
        prism(box_outline(x0, x1, z0, z1), 0, 0.004, top=0.0015, steps=min(bevel, 3))
      ),
    ),
  ]
  z = 0.915
  lamps = {
    "lamp_blue": 1.124,
    "black": 1.172,
    "lamp_green": 1.220,
    "button_blue": 1.268,
  }
  for name, x in lamps.items():
    lamp = prism(
      circle(0.0145, steps, (x, z)), 0.004, 0.014, top=0.003, steps=min(bevel, 3)
    )
    parts.append(Part(f"door_{name}", name, on_wall(lamp)))
  tags = [
    prism(box_outline(x - 0.0135, x + 0.0135, z + 0.02, z + 0.043), 0.004, 0.0055)
    for x in lamps.values()
  ]
  parts.append(Part("door_tags", "black", on_wall(join(*tags[:3]))))
  parts.append(Part("door_tag", "white", on_wall(tags[3])))
  x, z = 1.185, 0.740
  parts.append(
    Part(
      "switch_plate",
      "yellow",
      on_wall(
        prism(
          box_outline(x - 0.033, x + 0.033, z - 0.033, z + 0.033, 0.003, 2),
          0.004,
          0.012,
          top=0.001,
        )
      ),
    )
  )
  knob = [
    prism(circle(0.024, steps, (x, z)), 0.012, 0.022, top=0.002),
    prism(
      box_outline(x - 0.007, x + 0.007, z - 0.022, z + 0.022), 0.022, 0.040, top=0.002
    ),
  ]
  parts.append(Part("switch_knob", "red_dark", on_wall(join(*knob))))
  slot = prism(box_outline(0.782, 0.796, 0.667, 0.723), 0, 0.0008)
  lock = prism(
    box_outline(0.917, 0.937, 0.609, 0.641, 0.002, 1), 0.004, 0.008, top=0.001
  )
  parts.append(Part("door_lock", "black", on_wall(join(slot, lock))))
  return parts


def _logo(m) -> list[Part]:
  blue, grey = logo_outlines(m)
  x = m.upper_body.front_x
  parts = []
  for name, material, outlines, off in (
    ("logo", "logo", blue, 0.0004),
    ("logo_cuts", "grey", grey, 0.0007),
  ):
    meshes = [prism(o, off - 1e-4, off, h) for o, h in outlines]
    keep = []
    for mesh in meshes:  # only the side that is seen
      high = mesh.points[mesh.faces][..., 2].min(1) > off - 5e-5
      keep.append(mesh._replace(faces=mesh.faces[high], places=mesh.places[high]))
    parts.append(
      Part(name, material, moved(join(*keep), OPERATOR @ np.diag([1, 1, 1]), (x, 0, 0)))
    )
  return parts


def _wall(path: np.ndarray, low, high) -> Mesh:
  """Upright metal along a path in (x, y). It faces the right-hand side of the way."""
  n = len(path)
  low, high = np.broadcast_to(low, n), np.broadcast_to(high, n)
  return sheet(
    np.stack([np.column_stack([path, low]), np.column_stack([path, high])], 1)
  )


def _with_x(path: np.ndarray, x: float) -> np.ndarray:
  """The path with one more point where it passes x."""
  if np.abs(path[:, 0] - x).min() < 1e-9:
    return path
  k = int(np.flatnonzero((path[:-1, 0] - x) * (path[1:, 0] - x) < 0)[0])
  t = (x - path[k, 0]) / (path[k + 1, 0] - path[k, 0])
  return np.insert(path, k + 1, path[k] + t * (path[k + 1] - path[k]), 0)


def _cap(section: np.ndarray) -> Mesh:
  """Closes the first section of a bar. The section is convex and seen in the order
  given."""
  n = len(section)
  i = np.arange(1, n - 1)
  faces = np.stack([np.zeros(n - 2, int), i, i + 1], 1)
  return Mesh(section, faces, section[faces][..., [0, 2]])


def _inside_of_box(low, high, without=()) -> Mesh:
  """The walls of a room, seen from within. `without` are walls to leave out: -x, +x,
  up, ..."""
  box = block(low, high)
  corners = box.points[box.faces]
  out = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
  out /= np.linalg.norm(out, axis=1, keepdims=True)
  names = {
    "-x": (-1, 0, 0),
    "+x": (1, 0, 0),
    "-y": (0, -1, 0),
    "+y": (0, 1, 0),
    "down": (0, 0, -1),
    "up": (0, 0, 1),
  }
  keep = np.ones(len(out), bool)
  for name in without:
    keep &= out @ np.array(names[name]) < 0.9
  return box._replace(faces=box.faces[keep, ::-1], places=box.places[keep, ::-1])
