"""Stand a splat scan upright, in metres, with its floor at z = 0.

python -m pal_mjlab.photoreal.level_scan SCAN.ply --out LEVEL.ply --up 0 0 -1 \\
  --metres-per-unit 2.1
"""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import tyro

from pal_mjlab.photoreal.scene_pack import find_floor
from pal_mjlab.photoreal.splats import (
  Splats,
  lies_flat,
  load_splats,
  save_splats,
  thin_axes,
)


@dataclass
class LevelScanCfg:
  scan: tyro.conf.Positional[Path]
  out: Path
  up: tuple[float, float, float] = (0.0, 0.0, 1.0)
  """Which way is up in the scan, give or take 10 degrees."""
  metres_per_unit: float = 1.0
  """From something of known size, such as a door."""
  keep: tuple[float, float, float, float] | None = None
  """Only this part of the levelled floor plan: x and y from, x and y to, metres."""


def level_scan(splats: Splats, up: np.ndarray, metres_per_unit: float) -> Splats:
  """Turn, size and lower a scan so that its floor is level, at z = 0 and in metres.

  `up` has to be right to about 10 degrees. The level surfaces of the scan bring that down
  to a few, and a plane through the floor to a tenth.
  """
  splats = replace(
    splats,
    position=metres_per_unit * splats.position,
    scale=metres_per_unit * splats.scale,
  )
  splats = _stand(splats, _mean_level(splats, np.asarray(up, np.float64)))
  for _ in range(4):
    splats = _stand(splats, _floor_normal(splats))
  splats.position[:, 2] -= find_floor(splats)
  return splats


def cut_out(splats: Splats, box: tuple[float, float, float, float]) -> Splats:
  """The part of a scan over a rectangle of its floor plan: x and y from, x and y to."""
  plan = splats.position[:, :2]
  inside = ((plan > box[:2]) & (plan < box[2:])).all(1)
  return Splats(*(getattr(splats, field.name)[inside] for field in fields(splats)))


def _mean_level(splats: Splats, up: np.ndarray) -> np.ndarray:
  """The direction that the surfaces across `up` face, on average."""
  thin = thin_axes(splats).astype(np.float64)
  area = np.sort(splats.scale, 1)[:, 1:].prod(1) * splats.rgba[:, 3]
  up = up / np.linalg.norm(up)
  for degrees in (15, 5, 3, 3):
    along = thin @ up
    level = np.abs(along) > np.cos(np.radians(degrees))
    if not level.any():
      raise ValueError(f"no surface of the scan is level when {up.round(2)} is up")
    up = (np.sign(along[level]) * area[level]) @ thin[level]
    up /= np.linalg.norm(up)
  return up


def _floor_normal(splats: Splats) -> np.ndarray:
  """The normal of the plane that most of the splats on the floor lie in."""
  floor = lies_flat(splats) & (np.abs(splats.position[:, 2] - find_floor(splats)) < 0.1)
  x, y, z = splats.position[floor].astype(np.float64).T
  plane = np.stack([x, y, np.ones_like(x)], 1)
  on_it = np.ones(len(z), bool)
  for _ in range(10):
    slope, *_ = np.linalg.lstsq(plane[on_it], z[on_it], rcond=None)
    off = np.abs(z - plane @ slope)
    on_it = off <= max(2 * np.median(off[on_it]), 0.005)
  normal = np.array([-slope[0], -slope[1], 1.0])
  return normal / np.linalg.norm(normal)


def _stand(splats: Splats, up: np.ndarray) -> Splats:
  """Turn a scan by the shortest way that brings `up` to +z."""
  x, y, z = up
  if z > -0.999999:
    turn = np.array([1 + z, y, -x, 0.0])  # half way between the two
  else:
    turn = np.array([0.0, 1.0, 0.0, 0.0])
  turn /= np.linalg.norm(turn)
  return replace(
    splats,
    position=_rotate(turn, splats.position).astype(np.float32),
    rotation=_multiply(turn, splats.rotation).astype(np.float32),
  )


def _multiply(q: np.ndarray, others: np.ndarray) -> np.ndarray:
  """The quaternion product of q with each of the others, w x y z."""
  w, v = q[0], q[1:]
  s, u = others[:, :1].astype(np.float64), others[:, 1:].astype(np.float64)
  return np.concatenate([w * s - u @ v[:, None], w * u + s * v + np.cross(v, u)], 1)


def _rotate(q: np.ndarray, points: np.ndarray) -> np.ndarray:
  twice = 2 * np.cross(q[1:], points)
  return points + q[0] * twice + np.cross(q[1:], twice)


if __name__ == "__main__":
  cfg = tyro.cli(LevelScanCfg)
  level = level_scan(load_splats(cfg.scan), np.array(cfg.up), cfg.metres_per_unit)
  save_splats(cfg.out, cut_out(level, cfg.keep) if cfg.keep else level)
