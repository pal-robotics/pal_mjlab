"""A furnished room made of Gaussian splats, for the tests of the baked rooms."""

from dataclasses import fields

import numpy as np
from pal_mjlab.photoreal.splats import Splats

ROOM_HALF = np.array([3.5, 3.0, 1.5])
ROOM_CENTRE = np.array([0.0, 0.0, 1.5])


def _box(
  rng: np.random.Generator, centre: np.ndarray, half: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Flat splats on a jittered grid over a box: position, scale, and the axis across."""
  area = 8 * (half[0] * half[1] + half[1] * half[2] + half[2] * half[0])
  step = np.sqrt(area / count)
  positions, axes = [], []
  for axis in range(3):
    u, v = (k for k in range(3) if k != axis)
    cells = [max(1, round(2 * half[k] / step)) for k in (u, v)]
    grid = np.stack(np.meshgrid(*map(np.arange, cells), indexing="ij"), -1)
    for side in (-1, 1):
      at = (grid.reshape(-1, 2) + rng.uniform(0.2, 0.8, (grid[..., 0].size, 2))) / cells
      face = np.empty((len(at), 3))
      face[:, [u, v]] = (2 * at - 1) * half[[u, v]]
      face[:, axis] = side * half[axis]
      positions.append(face + centre)
      axes.append(np.full(len(at), axis))
  axis = np.concatenate(axes)
  scale = np.full((len(axis), 3), 0.75 * step)
  scale[np.arange(len(axis)), axis] *= 0.12
  return np.concatenate(positions), scale, axis


def _wall_colours(rng: np.random.Generator, position: np.ndarray) -> np.ndarray:
  """Smooth patterns with features of 10 to 40 cm, and a bright window on the +x wall."""
  colour = np.full((len(position), 3), 0.45)
  for _ in range(6):
    direction = rng.normal(size=3)
    direction *= np.pi / rng.uniform(0.1, 0.4) / np.linalg.norm(direction)
    wave = np.sin(position @ direction + rng.uniform(0, 2 * np.pi))
    colour += wave[:, None] * rng.uniform(0.02, 0.1, 3)
  x, y, z = position.T
  window = (x > ROOM_HALF[0] - 0.05) & (np.abs(y - 0.5) < 0.6) & (np.abs(z - 1.6) < 0.5)
  colour[window] = 0.98
  return colour


def keep(splats: Splats, mask: np.ndarray) -> Splats:
  return Splats(*(getattr(splats, field.name)[mask] for field in fields(splats)))


def join(*parts: Splats) -> Splats:
  names = [field.name for field in fields(Splats)]
  return Splats(*(np.concatenate([getattr(p, n) for p in parts]) for n in names))


def make_room(seed: int = 3, furniture: bool = True) -> Splats:
  """7 x 6 x 3 m, centred on x = y = 0, with its floor at z = 0."""
  rng = np.random.default_rng(seed)
  position, scale, _ = _box(rng, ROOM_CENTRE, ROOM_HALF, 400_000)
  parts = [(position, scale, _wall_colours(rng, position))]
  for _ in range(8 if furniture else 0):
    bearing, away = rng.uniform(-np.pi, np.pi), rng.uniform(1.5, 2.7)
    half = np.array([*rng.uniform(0.12, 0.4, 2), rng.uniform(0.3, 1.0)])
    centre = np.array([away * np.cos(bearing), away * np.sin(bearing), half[2]])
    centre[:2] = np.clip(centre[:2], half[:2] - [3.4, 2.9], [3.4, 2.9] - half[:2])
    position, scale, axis = _box(rng, centre, half, 9_000)
    checks = np.sign(np.sin((position - centre) * 18 + 0.5)).prod(1)
    light = np.array([0.75, 0.9, 1.0])[axis] * (1 + 0.25 * checks)
    parts.append((position, scale, rng.uniform(0.15, 0.75, 3) * light[:, None]))

  position, scale, colour = (
    np.concatenate(arrays) for arrays in zip(*parts, strict=True)
  )
  rotation = np.zeros((len(position), 4), np.float32)
  rotation[:, 0] = 1
  opacity = np.full(len(position), 0.97)
  return Splats(
    position=position.astype(np.float32),
    rotation=rotation,
    scale=scale.astype(np.float32),
    rgba=np.c_[np.clip(colour, 0, 1), opacity].astype(np.float32),
  )


def reflections(tilt_degrees: float = 0.0) -> Splats:
  """What a glossy floor leaves in a scan: huge, faint splats below it.

  Most are just under the floor, where they cover more area than the floor itself.
  """
  rng, count = np.random.default_rng(5), 320
  half = np.radians(tilt_degrees) / 2
  position = rng.uniform([-3, -2.5, -0.045], [3, 2.5, -0.02], (count, 3))
  position[:80, 2] = rng.uniform(-0.2, -0.1, 80)
  return Splats(
    position=position.astype(np.float32),
    rotation=np.tile(np.float32([np.cos(half), np.sin(half), 0, 0]), (count, 1)),
    scale=np.tile(np.float32([0.6, 0.6, 0.01]), (count, 1)),
    rgba=np.tile(np.float32([0.4, 0.3, 0.2, 0.4]), (count, 1)),
  )


def pole(x: float, y: float, half: float = 0.02, height: float = 2.0) -> Splats:
  """A thin red post that stands on the floor."""
  rng = np.random.default_rng(4)
  centre, size = np.array([x, y, height / 2]), np.array([half, half, height / 2])
  position, scale, _ = _box(rng, centre, size, 4_000)
  count = len(position)
  return Splats(
    position=position.astype(np.float32),
    rotation=np.tile(np.float32([1, 0, 0, 0]), (count, 1)),
    scale=scale.astype(np.float32),
    rgba=np.tile(np.float32([0.8, 0.05, 0.05, 0.97]), (count, 1)),
  )
