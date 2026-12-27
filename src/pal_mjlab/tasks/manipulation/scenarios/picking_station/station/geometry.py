"""Meshes out of flat outlines. Triangles are counter-clockwise from outside."""

from typing import NamedTuple

import numpy as np

_SHALLOW = np.cos(np.radians(25))
"""Bends of fewer degrees look round."""


class Mesh(NamedTuple):
  points: np.ndarray
  """(n, 3)"""
  faces: np.ndarray
  """(m, 3) numbers of points."""
  places: np.ndarray
  """(m, 3, 2) where each corner is on the texture, metres."""


def join(*meshes: Mesh) -> Mesh:
  first = np.cumsum([0] + [len(m.points) for m in meshes])
  return Mesh(
    np.concatenate([m.points for m in meshes]),
    np.concatenate([m.faces + n for m, n in zip(meshes, first[:-1], strict=True)]),
    np.concatenate([m.places for m in meshes]),
  )


def moved(mesh: Mesh, turn: np.ndarray | None = None, by=(0, 0, 0)) -> Mesh:
  points = mesh.points if turn is None else mesh.points @ np.asarray(turn).T
  return mesh._replace(points=points + np.asarray(by, float))


def frame(a, b) -> np.ndarray:
  """A turn that takes x to a and y to b."""
  a, b = np.asarray(a, float), np.asarray(b, float)
  return np.stack([a, b, np.cross(a, b)], 1)


UPRIGHT_X = frame((0, 1, 0), (0, 0, 1))
"""Outlines in (y, z) that grow along +x."""
UPRIGHT_Y = frame((0, 0, 1), (1, 0, 0))
"""Outlines in (z, x) that grow along +y."""


def rounded(corners, radii, steps: int) -> np.ndarray:
  """A closed outline with round corners, counter-clockwise (or clockwise, as given)."""
  corners = np.asarray(corners, float)
  radii = np.broadcast_to(radii, len(corners))
  out = []
  for i, (p, r) in enumerate(zip(corners, radii, strict=True)):
    if r <= 0:
      out.append(p[None])
      continue
    a, b = corners[i - 1] - p, corners[(i + 1) % len(corners)] - p
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    half = np.arccos(np.clip(a @ b, -1, 1)) / 2
    middle = (a + b) / np.linalg.norm(a + b)
    centre = p + middle * r / np.sin(half)
    start = p + a * r / np.tan(half) - centre
    end = p + b * r / np.tan(half) - centre
    t = np.linspace(0, 1, steps + 1)[:, None]
    angle = np.pi - 2 * half
    out.append(
      centre
      + (np.sin((1 - t) * angle) * start + np.sin(t * angle) * end) / np.sin(angle)
    )
  return np.concatenate(out)


def box_outline(x0, x1, y0, y1, radius=0.0, steps: int = 3) -> np.ndarray:
  return rounded([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], radius, steps)


def circle(radius: float, steps: int, centre=(0.0, 0.0)) -> np.ndarray:
  t = np.arange(steps) / steps * 2 * np.pi
  return np.stack([np.cos(t), np.sin(t)], 1) * radius + centre


def prism(
  outline, low: float, high: float, holes=(), top=0.0, bottom=0.0, steps: int = 1
) -> Mesh:
  """An outline in (x, y) that grows along z, with its edges rounded by `top` and
  `bottom`."""
  loops = [_turned(np.asarray(outline, float), +1)] + [
    _turned(np.asarray(h, float), -1) for h in holes
  ]
  t = np.linspace(0, np.pi / 2, steps + 1)
  rows = []  # how far in, and how high
  rows += (
    [(bottom * (1 - np.sin(a)), low + bottom * (1 - np.cos(a))) for a in t]
    if bottom
    else [(0, low)]
  )
  rows += (
    [(top * (1 - np.cos(a)), high - top * (1 - np.sin(a))) for a in t]
    if top
    else [(0, high)]
  )
  rows = np.array(rows)
  points, faces, places = [], [], []
  caps = [[], []]
  count = 0
  for number, loop in enumerate(loops):
    n = len(loop)
    ring = [np.column_stack([_inset(loop, d), np.full(n, z)]) for d, z in rows]
    points += ring
    around = np.concatenate(
      [[0], np.cumsum(np.linalg.norm(np.roll(loop, -1, 0) - loop, axis=1))]
    )
    around += 0.377 * number  # no two holes show the same grain
    up = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(rows, axis=0).T))])
    i, k = np.meshgrid(np.arange(n), np.arange(len(rows) - 1), indexing="ij")
    i, k = i.ravel(), k.ravel()
    j = (i + 1) % n
    a, b, c, d = (
      count + k * n + i,
      count + k * n + j,
      count + (k + 1) * n + j,
      count + (k + 1) * n + i,
    )
    faces += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    ta, tb = np.stack([around[i], up[k]], 1), np.stack([around[i + 1], up[k]], 1)
    tc, td = (
      np.stack([around[i + 1], up[k + 1]], 1),
      np.stack([around[i], up[k + 1]], 1),
    )
    places += [np.stack([ta, tb, tc], 1), np.stack([ta, tc, td], 1)]
    caps[0].append((ring[0][:, :2], count))
    caps[1].append((ring[-1][:, :2], count + (len(rows) - 1) * n))
    count += len(rows) * n
  for side, cap in enumerate(caps):
    flat = np.concatenate([p for p, _ in cap])
    numbers = np.concatenate([first + np.arange(len(p)) for p, first in cap])
    triangles = triangulate([p for p, _ in cap])
    if side == 0:
      triangles = triangles[:, ::-1]
    faces.append(numbers[triangles])
    places.append(flat[triangles][..., ::-1])  # along y first: the way the grain runs
  return Mesh(np.concatenate(points), np.concatenate(faces), np.concatenate(places))


def sheet(
  grid: np.ndarray, places: np.ndarray | None = None, keep: np.ndarray | None = None
) -> Mesh:
  """A surface through points (n, m, 3). It faces the side from which n runs right and m
  up."""
  n, m = grid.shape[:2]
  if places is None:
    along = np.concatenate(
      [[0], np.cumsum(np.linalg.norm(np.diff(grid, axis=0), axis=-1).mean(1))]
    )
    up = np.concatenate(
      [[0], np.cumsum(np.linalg.norm(np.diff(grid, axis=1), axis=-1).mean(0))]
    )
    places = np.stack(np.meshgrid(along, up, indexing="ij"), -1)
  i = np.arange(n * m).reshape(n, m)
  cells = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1)
  cells = cells[keep] if keep is not None else cells.reshape(-1, 4)
  faces = cells[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
  mesh = Mesh(grid.reshape(-1, 3), faces, places.reshape(-1, 2)[faces])
  corners = mesh.points[faces]
  area = np.linalg.norm(
    np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
  )
  return mesh._replace(faces=faces[area > 1e-12], places=mesh.places[area > 1e-12])


def tube(path: np.ndarray, radius: float, steps: int) -> Mesh:
  """A round bar along a path of points (n, 3), with flat ends."""
  path = np.asarray(path, float)
  ahead = np.gradient(path, axis=0)
  ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
  side = np.cross(ahead, (0.0, 0.0, 1.0))
  short = np.linalg.norm(side, axis=1) < 1e-3
  side[short] = np.cross(ahead[short], (0.0, 1.0, 0.0))
  side /= np.linalg.norm(side, axis=1, keepdims=True)
  up = np.cross(side, ahead)
  t = np.arange(steps + 1) / steps * 2 * np.pi
  grid = path[:, None] + radius * (
    np.cos(t)[None, :, None] * side[:, None] + np.sin(t)[None, :, None] * up[:, None]
  )
  wall = sheet(grid)
  ends = []
  for ring, middle, flip in ((grid[0], path[0], 0), (grid[-1], path[-1], 1)):
    points = np.concatenate([middle[None], ring[:-1]])
    i = np.arange(steps)
    faces = np.stack([np.zeros(steps, int), 1 + (i + 1) % steps, 1 + i], 1)
    faces = faces[:, ::-1] if flip else faces
    flat = radius * np.concatenate([[(0, 0)], np.stack([np.cos(t), np.sin(t)], 1)[:-1]])
    ends.append(Mesh(points, faces, flat[faces]))
  return join(wall, *ends)


def normals(mesh: Mesh) -> np.ndarray:
  """(m, 3, 3): one for each corner of each triangle. Only shallow bends are
  smoothed."""
  corners = mesh.points[mesh.faces]
  across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
  flat = across / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-20)
  _, spot = np.unique(mesh.points.round(6), axis=0, return_inverse=True)
  at = spot.reshape(-1)[mesh.faces].ravel()
  order = np.argsort(at, kind="stable")
  face, count = order // 3, np.bincount(at)
  count = count[count > 0]
  each = np.repeat(count, count)
  first = np.repeat(np.cumsum(count) - count, count)
  mine = np.repeat(np.arange(len(face)), each)
  other = np.arange(len(mine)) - np.repeat(np.cumsum(each) - each, each) + first[mine]
  near = (flat[face[mine]] * flat[face[other]]).sum(1) > _SHALLOW
  mine, other = mine[near], other[near]
  total = np.stack(
    [np.bincount(mine, across[face[other], k], len(face)) for k in range(3)], 1
  )
  out = np.zeros_like(total)
  out[order] = total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)
  return out.reshape(-1, 3, 3)


def triangulate(loops: list[np.ndarray]) -> np.ndarray:
  """Triangles (m, 3) of an outline and the holes in it, as numbers of all points in
  order."""
  numbers = [list(range(len(loops[0])))]
  points = np.concatenate(loops)
  first = len(loops[0])
  holes = []
  for loop in loops[1:]:
    holes.append(list(range(first, first + len(loop))))
    first += len(loop)
  ring = numbers[0]
  # Cut from every hole to the outline, the one farthest to the right first.
  for hole in sorted(holes, key=lambda h: -points[h, 0].max()):
    start = int(np.argmax(points[hole, 0]))
    p = points[hole[start]]
    best = None
    for k, number in sorted(
      enumerate(ring), key=lambda q: np.sum((points[q[1]] - p) ** 2)
    ):
      if not _blocked(p, points[number], ring, [h for h in holes], points):
        best = k
        break
    assert best is not None, "no way from a hole to the outline"
    ring = ring[: best + 1] + hole[start:] + hole[: start + 1] + ring[best:]
  triangles = []
  ring = list(ring)
  while len(ring) > 3:
    for k in range(len(ring)):
      a, b, c = ring[k - 1], ring[k], ring[(k + 1) % len(ring)]
      pa, pb, pc = points[a], points[b], points[c]
      if _cross(pb - pa, pc - pb) <= 1e-14:
        continue
      rest = points[[i for i in ring if i not in (a, b, c)]]
      if len(rest) and _inside(rest, pa, pb, pc).any():
        continue
      triangles.append((a, b, c))
      del ring[k]
      break
    else:  # only slivers are left
      k = int(
        np.argmin(
          [
            abs(
              _cross(
                points[ring[i]] - points[ring[i - 1]],
                points[ring[(i + 1) % len(ring)]] - points[ring[i]],
              )
            )
            for i in range(len(ring))
          ]
        )
      )
      del ring[k]
  triangles.append(tuple(ring))
  return np.array(triangles)


def _cross(a, b):
  return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _inside(p, a, b, c) -> np.ndarray:
  e = 1e-12
  apart = (
    (np.abs(p - a).max(1) > 1e-9)
    & (np.abs(p - b).max(1) > 1e-9)
    & (np.abs(p - c).max(1) > 1e-9)
  )
  return (
    apart
    & (_cross(b - a, p - a) > -e)
    & (_cross(c - b, p - b) > -e)
    & (_cross(a - c, p - c) > -e)
  )


def _blocked(p, q, ring, holes, points) -> bool:
  """Whether the straight way from p to q crosses any line."""
  for loop in [ring, *holes]:
    a, b = points[loop], points[np.roll(loop, -1)]
    d1, d2 = _cross(q - p, a - p), _cross(q - p, b - p)
    d3, d4 = _cross(b - a, p - a), _cross(b - a, q - a)
    if ((d1 * d2 < -1e-16) & (d3 * d4 < -1e-16)).any():
      return True
  return False


def _turned(loop: np.ndarray, way: int) -> np.ndarray:
  keep = np.linalg.norm(loop - np.roll(loop, 1, 0), axis=1) > 1e-7
  loop = loop[keep]
  area = np.sum(_cross(loop, np.roll(loop, -1, 0)))
  return loop if area * way > 0 else loop[::-1]


def _inset(loop: np.ndarray, by: float) -> np.ndarray:
  """The outline moved to its left (inwards, if it is counter-clockwise)."""
  if by == 0:
    return loop
  ahead = np.roll(loop, -1, 0) - loop
  ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
  left = np.stack([-ahead[:, 1], ahead[:, 0]], 1)
  before = np.roll(left, 1, 0)
  middle = left + before
  return loop + by * middle * 2 / np.maximum((middle**2).sum(1, keepdims=True), 0.5)
