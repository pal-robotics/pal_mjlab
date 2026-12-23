"""The shape of a euro box, in metres. Its origin is the middle of its underside.

Sizes marked (c) are from Mecalux's catalogue "Plastic boxes and drawers", (p) were measured
in its photographs with a camera fitted to the 600 x 400 mm rim, give or take 3 mm, and (e)
are estimates.
"""

from functools import lru_cache
from typing import Literal, NamedTuple, get_args

import numpy as np

Design = Literal["ribbed", "panelled"]
DESIGNS: tuple[Design, ...] = get_args(Design)
"""Thin ribs and handles on the short sides, or smooth panels and a handle on every side."""
HEIGHTS = (0.12, 0.17, 0.24, 0.32, 0.42)  # (c)

LENGTH, WIDTH = 0.6, 0.4  # (c)
INNER_LENGTH, INNER_WIDTH = 0.5685, 0.3685  # (c)
SIDE = (LENGTH - INNER_LENGTH) / 2
"""From the inside of a wall to the outside of the rim and the ribs."""
FLOOR = 0.02  # (c), with a reinforced base
FOOT = 0.01  # (p)
"""How far up the ribs begin. The foot under them fits into the rim of another crate."""
WALL = 0.0025  # (e)
LOWEST_WITH_HANDLES = 0.2  # (c) shows none at 170 mm, and handles at 240 mm

_CORNER = 0.012  # (p), the radius inside
_SLOPE = 0.005  # (e), metres that the walls lean outwards per metre
_ROUND = 0.0025  # (e), of the rim and the foot
_FILLET = 0.006  # (e), between walls and floor
_BEVEL = 0.0008  # (e), of ribs
_STEEP = 0.0004  # (e), how much the sides of a rib lean
_HOLE_CORNER = 0.004  # (e)
_HOLE_EDGE = 0.0012  # (e)
_SHALLOW = np.cos(np.radians(25))
"""Bends of fewer degrees look round."""


class Hole(NamedTuple):
  """Of a handle. Left and right are from the middle of the side, seen from outside."""

  left: float
  right: float
  bottom: float
  top: float


class Rib(NamedTuple):
  """A raised rectangle on the outside. `start` and `end` run around the crate."""

  start: float
  end: float
  bottom: float
  top: float
  out: float = SIDE
  """From the inside of the wall."""


class Mesh(NamedTuple):
  points: np.ndarray
  """(n, 3)"""
  faces: np.ndarray
  """(m, 3) numbers of points, counter-clockwise from outside."""
  normals: np.ndarray
  """(j, 3)"""
  normal_faces: np.ndarray
  """(m, 3) numbers of normals."""
  places: np.ndarray
  """(k, 2) on the crate's sheet of texture, metres."""
  place_faces: np.ndarray
  """(m, 3) numbers of places."""


class Outside(NamedTuple):
  """The lines of the grid that the outside is made of, and where they are on the texture.

  There, the sides of the ribs are laid out flat, so that they get their share of it.
  """

  around: np.ndarray
  up: np.ndarray
  out: np.ndarray
  """(around, up), from the inside of the wall."""
  flat_around: np.ndarray
  flat_up: np.ndarray


class Sheet(NamedTuple):
  """Where on the texture each part of a crate begins, metres."""

  size: tuple[float, float]
  outside: tuple[float, float]
  inside: tuple[float, float]
  rim: tuple[float, float]
  floor: tuple[float, float]
  underside: tuple[float, float]
  handles: tuple[float, float]


# The way around the crate starts in the middle of a corner and runs counter-clockwise, seen
# from above, past the sides that face +x, +y, -x and -y. Corners count as long as they are
# on the outside.
HALF = np.array([INNER_LENGTH, INNER_WIDTH, INNER_LENGTH, INNER_WIDTH]) / 2
_STRAIGHT = 2 * (np.roll(HALF, 1) - _CORNER)
_ARC = np.pi / 2 * (_CORNER + SIDE)
AROUND = float(np.sum(_STRAIGHT + _ARC))
ENDS = np.cumsum(_STRAIGHT + _ARC)
MIDDLES = ENDS - (_STRAIGHT + _ARC) / 2
"""Of the four sides, on the way around."""


def handle_holes(height: float, design: Design) -> list[tuple[int, Hole]]:
  """The open handles, as pairs of a side (0 to 3: +x, +y, -x, -y) and its hole."""
  if height < LOWEST_WITH_HANDLES:
    return []
  if design == "ribbed":
    hole = Hole(-0.057, 0.057, height - 0.05, height - 0.026)  # (p)
    return [(side, hole) for side in (0, 2)]
  hole = Hole(-0.071, 0.071, height - 0.044, height - 0.014)  # (p)
  return [(side, hole) for side in range(4)]


def ribs(height: float, design: Design) -> list[Rib]:
  """Everything that stands out from the wall."""
  raised = (_ribbed if design == "ribbed" else _panelled)(height)
  wide, out = (0.003, SIDE) if design == "ribbed" else (0.004, 0.0142)
  for side, hole in handle_holes(height, design):
    left, right = MIDDLES[side] + hole.left, MIDDLES[side] + hole.right
    frame = (left - wide, right + wide, hole.bottom - wide, hole.top + wide)
    raised.append(Rib(*frame, out))
  return raised


def _ribbed(height: float) -> list[Rib]:
  """Everything here is (p), except how thick the ribs are (e)."""
  thin = 0.003
  second, third = height - 0.026, height - 0.053
  beside_corners = (0.155, 0.255)  # on the short and on the long sides
  raised = [
    _all_around(height - 0.005, height + 1),
    _all_around(second, second + thin),
    _all_around(FOOT, FOOT + thin),
  ]
  for side in range(4):
    end = beside_corners[side % 2]
    long = side % 2 == 1
    for u in (-end, end):
      raised.append(_upright(side, u, thin, FOOT, height))
    for u in (-0.0585, -0.02, 0.02, 0.0585):
      full = long and abs(u) > 0.05
      raised.append(_upright(side, u, thin, FOOT if full else second, height))
    if not long:
      raised.append(_upright(side, 0, 2 * end, third, third + thin))
      for u in (-0.0585, 0.0585):
        raised.append(_upright(side, u, thin, third, second))
    corner = ENDS[side]
    raised.append(Rib(corner - 0.012, corner + 0.012, FOOT, height, 0.0095))
    before, after = MIDDLES[side] + end, MIDDLES[(side + 1) % 4]
    after = after + AROUND * (side == 3) - beside_corners[(side + 1) % 2]
    for up in FOOT + 0.0255 * np.arange(1, 5):
      if up < second - 0.015:
        raised.append(Rib(before, after, up, up + thin))
  return raised


def _panelled(height: float) -> list[Rib]:
  """Places are (p), and how far everything stands out is (e)."""
  band = height - 0.048
  raised = [
    _all_around(FOOT, height + 1, 0.0095),
    _all_around(height - 0.008, height + 1),
    _all_around(band, height + 1, 0.013),
    _all_around(FOOT, FOOT + 0.012, 0.0125),
  ]
  for side in range(4):
    corner = ENDS[side]
    raised.append(Rib(corner - 0.05, corner + 0.05, FOOT, height, 0.0118))
    for u in (-0.032, -0.016, 0, 0.016, 0.032):  # with flutes between them
      raised.append(Rib(corner + u - 0.0055, corner + u + 0.0055, FOOT, height, 0.0145))
    if side % 2:
      for u in (-0.0785, 0.0785):  # beside the handle and down to the foot
        raised.append(_upright(side, u, 0.008, FOOT, height, 0.0142))
    elif height > 0.2:  # raised places for labels
      top = min(0.12, band - 0.03)
      raised.append(_upright(side, -0.07, 0.15, 0.045, top, 0.0107))
      raised.append(_upright(side, 0.11, 0.05, 0.07, top, 0.0107))
  return raised


def _all_around(bottom: float, top: float, out: float = SIDE) -> Rib:
  return Rib(-AROUND, 2 * AROUND, bottom, top, out)


def _upright(
  side: int, u: float, wide: float, bottom: float, top: float, out: float = SIDE
) -> Rib:
  at = MIDDLES[side] + u
  return Rib(at - wide / 2, at + wide / 2, bottom, top, out)


def relief(raised: list[Rib], around: np.ndarray, up: np.ndarray) -> np.ndarray:
  """How far the outside is from the inside of the wall, at places around and up."""
  out = np.full(np.broadcast(around, up).shape, WALL)
  for rib in raised:
    # Ribs may go on past the end of the way around, where it starts again.
    turns = [
      np.minimum(around + turn - rib.start, rib.end - around - turn)
      for turn in (-AROUND, 0, AROUND)
    ]
    inside = np.minimum(np.max(turns, 0), np.minimum(up - rib.bottom, rib.top - up))
    lower = np.interp(inside, [0, _STEEP, _STEEP + _BEVEL], [rib.out, _BEVEL, 0])
    out = np.where(inside > 1e-6, np.maximum(out, rib.out - lower), out)
  return out


@lru_cache(maxsize=8)
def outside(height: float, design: Design) -> Outside:
  raised = ribs(height, design)
  around, up = _grid(height, raised, handle_holes(height, design))
  out = relief(raised, around[:, None], up[None])
  out = out - _rounded(height - up, _ROUND) - _rounded(up, _ROUND)

  def laid_flat(lines: np.ndarray, axis: int) -> np.ndarray:
    steep = np.abs(np.diff(out, axis=axis)).max(1 - axis)
    return np.concatenate([[0], np.cumsum(np.hypot(np.diff(lines), steep))])

  return Outside(around, up, out, laid_flat(around, 0), laid_flat(up, 1))


def sheet(height: float, design: Design) -> Sheet:
  gap = 0.01
  shape = outside(height, design)
  inside = shape.flat_up[-1] + gap
  rim = inside + height + gap
  floor = rim + 0.02 + gap
  return Sheet(
    size=(max(shape.flat_around[-1], AROUND), floor + WIDTH),
    outside=(0, 0),
    inside=(0, inside),
    rim=(0, rim),
    floor=(0, floor),
    underside=(LENGTH + gap, floor),
    handles=(2 * (LENGTH + gap), floor),
  )


def crate_mesh(height: float, design: Design) -> Mesh:
  """The surface that is seen. It is closed, so that it has an inside and an outside."""
  if not 0.12 <= height <= 0.42:
    raise ValueError(f"a euro box is 0.12 to 0.42 m high, not {height}")
  holes = handle_holes(height, design)
  around, up, out, flat_around, flat_up = outside(height, design)
  parts, surface = sheet(height, design), _Surface()
  bend = 1 - np.sin(np.linspace(0, np.pi / 2, 5))
  up_inside = [height - _ROUND * bend, FLOOR + _FILLET * bend]
  for _, hole in holes:  # the same rows as outside, to join them
    up_inside.append(up[(up > hole.bottom - 0.002) & (up < hole.top + 0.002)])
  up_inside = _lines(up_inside, FLOOR, height)

  def wall(rows: np.ndarray, out: np.ndarray, edge: float) -> np.ndarray:
    """Points of one face of the wall, (around, rows), as numbers."""
    s, z = np.broadcast_arrays(around[:, None], rows[None])
    s, z, out = s.copy(), z.copy(), out - _SLOPE * (height - rows)
    for side, hole in holes:
      left, right = MIDDLES[side] + hole.left, MIDDLES[side] + hole.right
      beside, over = (
        np.minimum(s - left, right - s),
        np.minimum(z - hole.bottom, hole.top - z),
      )
      out = out + edge * (np.abs(np.minimum(beside, over)) < 1e-6)
      corner = (np.abs(beside) < 1e-6) & (np.abs(over) < 1e-6)
      shift = _HOLE_CORNER * (1 - np.sqrt(0.5)) * corner
      s = s + shift * np.sign(MIDDLES[side] - s)
      z = z + shift * np.sign((hole.bottom + hole.top) / 2 - z)
    flat, normal = _trace(s[:-1])
    points = np.concatenate([flat + normal * out[:-1, :, None], z[:-1, :, None]], -1)
    numbers = surface.add_points(points)
    return np.concatenate([numbers, numbers[:1]])  # the way around is closed

  def kept(rows: np.ndarray) -> np.ndarray:
    """Which cells of the wall are not in a handle, (around - 1, rows - 1)."""
    s, z = (around[:-1] + around[1:]) / 2, (rows[:-1] + rows[1:]) / 2
    keep = np.ones((len(s), len(z)), dtype=bool)
    for side, hole in holes:
      beside = np.abs(s - MIDDLES[side]) < hole.right
      keep &= ~(beside[:, None] & (z > hole.bottom) & (z < hole.top))
    return keep

  def places(columns, rows, corner: tuple[float, float]) -> np.ndarray:
    return np.stack(np.meshgrid(columns, rows, indexing="ij"), -1) + corner

  outer = wall(up, out, -_HOLE_EDGE)
  out = _rounded(height - up_inside, _ROUND) - _rounded(up_inside - FLOOR, _FILLET)
  inner = wall(up_inside, np.broadcast_to(out, (len(around), len(out))), _HOLE_EDGE)

  surface.add_grid(outer, places(flat_around, flat_up, parts.outside), kept(up))
  surface.add_grid(
    inner[::-1], places(around, up_inside, parts.inside)[::-1], kept(up_inside)[::-1]
  )
  rim = np.stack([outer[:, -1], inner[:, -1]], 1)
  surface.add_grid(rim, places(around, [0.002, 0.018], parts.rim))
  surface.add_cap(inner[:-1, 0], around[:-1], FLOOR, parts.floor)
  surface.add_cap(outer[:-1, 0], around[:-1], 0, parts.underside)
  for number, (side, hole) in enumerate(holes):
    left, right = MIDDLES[side] + hole.left, MIDDLES[side] + hole.right
    loops = []
    for numbers, rows in ((outer, up), (inner, up_inside)):
      across = np.flatnonzero((around > left - 1e-6) & (around < right + 1e-6))
      over = np.flatnonzero((rows > hole.bottom - 1e-6) & (rows < hole.top + 1e-6))
      block = numbers[np.ix_(across, over)]
      loops.append(
        np.concatenate(
          [block[:, 0], block[-1, 1:], block[-2::-1, -1], block[0, -2::-1]]
        )
      )
    tunnel = np.stack(loops, 1)
    steps = np.diff(surface.points[tunnel[:, 0]], axis=0)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(steps, axis=1))])
    place = np.stack(np.meshgrid(along, [0.002, 0.018], indexing="ij"), -1)
    surface.add_grid(tunnel, place + parts.handles + (0, 0.02 * number))
  return surface.mesh()


LABEL = (0.09, 0.048)
"""Width and height, metres (p)."""
_PAPER = 0.0002


def label_mesh(height: float, design: Design) -> Mesh:
  """A sticker on the side that faces -x, near its right end, as thick as paper."""
  raised = ribs(height, design)
  if design == "ribbed":
    u, z = 0.093, max(height - 0.12, 0.04)  # (p)
  else:
    u, z = -0.07, min(0.085, height / 2 - 0.013)  # (p), on the raised place
  corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2 * LABEL
  s, up = MIDDLES[2] + u + corners[:, 0], z + corners[:, 1]
  wall = relief(raised, s, up).max() - _SLOPE * (height - up)
  flat, normal = _trace(s)
  sheets = [
    np.column_stack([flat + normal * (wall + out)[:, None], up]) for out in (0, _PAPER)
  ]
  surface = _Surface()
  behind, front = surface.add_points(np.stack(sheets))
  places = np.array([[[0, 0], [0, 1]], [[1, 0], [1, 1]]], dtype=float)
  surface.add_grid(front[[[0, 3], [1, 2]]], places)
  surface.add_grid(behind[[[1, 2], [0, 3]]], places)
  edge = np.stack([np.append(behind, behind[0]), np.append(front, front[0])], 1)
  surface.add_grid(edge, np.zeros((5, 2, 2)))
  return surface.mesh()


def _grid(
  height: float, raised: list[Rib], holes: list[tuple[int, Hole]]
) -> tuple[np.ndarray, np.ndarray]:
  """Lines around the crate and rows up its outside, wherever it bends."""
  bend = 1 - np.sin(np.linspace(0, np.pi / 2, 5))
  edge = np.array([0, _STEEP, _STEEP + _BEVEL])
  around, up = [], [height - _ROUND * bend, _ROUND * bend]
  for rib in raised:
    if rib.end - rib.start < AROUND:
      around += [(rib.start + edge) % AROUND, (rib.end - edge) % AROUND]
    up += [rib.bottom + edge, rib.top - edge]
  for end in ENDS:
    around.append((end + np.linspace(-_ARC / 2, _ARC / 2, 9)) % AROUND)
  edge = np.array([-_HOLE_EDGE, 0, _HOLE_CORNER])
  for side, hole in holes:
    around += [MIDDLES[side] + hole.left + edge, MIDDLES[side] + hole.right - edge]
    up += [hole.bottom + edge, hole.top - edge]
  return _lines(around, 0, AROUND), _lines(up, 0, height)


def _lines(places: list[np.ndarray], first: float, last: float) -> np.ndarray:
  """The lines of a grid, in order, without those that all but coincide."""
  lines = np.unique(np.concatenate([[first, last], *places]))
  lines = lines[(lines >= first) & (lines <= last)]
  lines = lines[np.diff(lines, prepend=-1) > 1e-5]
  lines[-1] = last
  return lines


def _rounded(distance: np.ndarray, radius: float) -> np.ndarray:
  """How much a rounded edge falls back, by the distance from where it would be sharp."""
  short = np.clip(radius - distance, 0, radius)
  return radius - np.sqrt(radius**2 - short**2)


def _trace(around: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """The inside of the wall, seen from above: points (..., 2) and the way out from there."""
  side = np.minimum(np.searchsorted(ENDS, around, side="right"), 3)
  u = around - MIDDLES[side]
  straight = np.clip(u, -_STRAIGHT[side] / 2, _STRAIGHT[side] / 2)
  turn = side * np.pi / 2
  out = np.stack([np.cos(turn), np.sin(turn)], -1)
  along = np.stack([-out[..., 1], out[..., 0]], -1)
  angle = ((u - straight) / _ARC * np.pi / 2)[..., None]
  normal = np.cos(angle) * out + np.sin(angle) * along
  centre = (HALF[side] - _CORNER)[..., None] * out + straight[..., None] * along
  return centre + _CORNER * normal, normal


def _smooth_normals(
  points: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Normals (j, 3), and which of them each corner of each triangle has.

  Only shallow bends are smoothed, such as those of a rounded corner. MuJoCo's own normals
  smooth the edges of the ribs too, which leaves streaks on the flat panels beside them.
  """
  corners = points[faces]
  across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
  flat = across / np.linalg.norm(across, axis=1, keepdims=True)
  # Every pair of triangles that share a point.
  order = np.argsort(faces.ravel(), kind="stable")
  face = order // 3
  count = np.bincount(faces.ravel())
  each = np.repeat(count, count)
  first = np.repeat(np.cumsum(count) - count, count)
  mine = np.repeat(np.arange(len(face)), each)
  other = np.arange(len(mine)) - np.repeat(np.cumsum(each) - each, each) + first[mine]
  near = (flat[face[mine]] * flat[face[other]]).sum(1) > _SHALLOW
  mine, other = mine[near], other[near]
  total = np.zeros((len(face), 3))
  for axis in range(3):
    weights = across[face[other], axis]
    total[:, axis] = np.bincount(mine, weights, len(face))
  normals = np.zeros_like(total)
  normals[order] = total / np.linalg.norm(total, axis=1, keepdims=True)
  normals, numbers = np.unique(normals.round(7), axis=0, return_inverse=True)
  return normals, numbers.reshape(-1, 3)


class _Surface:
  """Collects points and triangles."""

  def __init__(self) -> None:
    self.points = np.zeros((0, 3))
    self._faces, self._places, self._place_faces = [], [], []
    self._num_places = 0

  def add_points(self, points: np.ndarray) -> np.ndarray:
    first = len(self.points)
    self.points = np.concatenate([self.points, points.reshape(-1, 3)])
    return np.arange(first, len(self.points)).reshape(points.shape[:-1])

  def add_grid(
    self, numbers: np.ndarray, places: np.ndarray, keep: np.ndarray | None = None
  ) -> None:
    """Two triangles per cell of a grid of points, (n, m), with their places (n, m, 2)."""
    here = np.arange(numbers.size).reshape(numbers.shape)
    corners = [here[:-1, :-1], here[1:, :-1], here[1:, 1:], here[:-1, 1:]]
    cells = np.stack(corners, -1)[slice(None) if keep is None else keep].reshape(-1, 4)
    self._add(numbers.ravel(), places, cells[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3))

  def add_cap(
    self, ring: np.ndarray, around: np.ndarray, up: float, corner: tuple[float, float]
  ) -> None:
    """Close the crate's floor (up > 0) or its underside, inside a ring of points."""
    x, y = HALF[0] - 0.03, HALF[1] - 0.03
    middle = np.array([[x, y, up], [-x, y, up], [-x, -y, up], [x, -y, up]])
    numbers = np.concatenate([ring, self.add_points(middle)])
    # Each point belongs to the nearest corner. Corner 0 is between the sides +x and +y.
    near = np.searchsorted(MIDDLES, around, side="right") - 1
    n = len(ring)
    here, after = np.arange(n), (np.arange(n) + 1) % n
    faces = [np.stack([here, after, n + near[after] % 4], 1)]
    step = near[here] % 4 != near[after] % 4
    last, following = near[here][step] % 4, near[after][step] % 4
    faces.append(np.stack([here[step], n + following, n + last], 1))
    faces.append(n + np.array([[0, 1, 2], [0, 2, 3]]))
    faces = np.concatenate(faces)
    places = self.points[numbers, :2] + (LENGTH / 2, WIDTH / 2) + corner
    self._add(numbers, places, faces if up > 0 else faces[:, ::-1])

  def _add(self, numbers: np.ndarray, places: np.ndarray, faces: np.ndarray) -> None:
    self._faces.append(numbers[faces])
    self._places.append(places.reshape(-1, 2))
    self._place_faces.append(faces + self._num_places)
    self._num_places += len(self._places[-1])

  def mesh(self) -> Mesh:
    """Without the points that only a handle's missing cells would have used."""
    used, faces = np.unique(np.concatenate(self._faces), return_inverse=True)
    points, faces = self.points[used], faces.reshape(-1, 3)
    return Mesh(
      points,
      faces,
      *_smooth_normals(points, faces),
      np.concatenate(self._places),
      np.concatenate(self._place_faces),
    )
