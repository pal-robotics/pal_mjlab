"""Compare a scene pack with the scan it was baked from.

python -m pal_mjlab.photoreal.report SCAN.ply PACK --out sheet.png
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
import warp as wp
from PIL import Image

from pal_mjlab.photoreal.bake import draw_splats
from pal_mjlab.photoreal.camera_mount import TORSO_D435I
from pal_mjlab.photoreal.room import EnvRooms, RoomPool, draw_room, pack_srgb
from pal_mjlab.photoreal.scene_pack import HEADINGS, ScenePack
from pal_mjlab.photoreal.splats import load_splats

_VIEWS = 4
"""Per spot."""


@dataclass
class ReportCfg:
  scan: tyro.conf.Positional[Path]
  pack: tyro.conf.Positional[Path]
  out: Path
  """The contact sheet: splats, baked, and their difference times 3."""
  heights: tuple[float, float] | None = None
  """Lowest and highest camera, metres above the floor. By default 15 cm to either side
  of the pack's own."""
  device: str = "cuda:0"


class _NoForeground:
  def __init__(self, shape: tuple[int, int, int], device: str) -> None:
    self.linear = wp.zeros(shape, dtype=wp.vec3, device=device)
    self.coverage = wp.zeros(shape, dtype=wp.float32, device=device)


def random_views(
  pack: ScenePack,
  spots: np.ndarray,
  rng: np.random.Generator,
  heights: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """A camera at each of the spots, anywhere in the range that the packs are made for.

  That is 30 cm to either side and between the two heights over the floor (by default 15 cm
  up or down), at a clear heading, looking 30 degrees down give or take 11.

  Returns:
    Positions (k, 3) and rotations (k, 3, 3), camera to room.
  """
  count = len(spots)
  low, high = heights or (pack.camera_height - 0.15, pack.camera_height + 0.15)
  middle = np.full(count, pack.floor_z + (low + high) / 2)
  reach = [0.3, 0.3, (high - low) / 2]
  position = np.c_[pack.spot_xy[spots], middle] + rng.uniform(-1, 1, (count, 3)) * reach
  headings = [rng.choice(np.flatnonzero(pack.clear_headings[spot])) for spot in spots]
  bearing = np.array(headings) * 2 * np.pi / HEADINGS
  down = np.radians(30 + rng.uniform(-11, 11, count))
  zero = np.zeros(count)
  right = np.stack([np.sin(bearing), -np.cos(bearing), zero], 1)
  level = np.stack([np.cos(bearing), np.sin(bearing), zero], 1)
  ahead = np.cos(down)[:, None] * level - np.sin(down)[:, None] * [0, 0, 1]
  return position, np.stack([right, np.cross(right, ahead), -ahead], 2)


def psnr(images: np.ndarray, reference: np.ndarray) -> float:
  error = np.square(images.astype(np.float64) - reference).mean()
  return float(10 * np.log10(255**2 / error))


def report(cfg: ReportCfg) -> None:
  mount, device = TORSO_D435I, cfg.device
  pack, pool = ScenePack.load(cfg.pack), RoomPool([cfg.pack], device=device)
  spots = np.repeat(np.arange(pool.num_spots), _VIEWS)
  position, rotation = random_views(pack, spots, np.random.default_rng(0), cfg.heights)
  size = (mount.width, mount.height)
  splats = load_splats(cfg.scan)
  reference, _ = draw_splats(splats, position, rotation, mount.fovy, *size)

  shape = (len(spots), mount.height, mount.width)
  rooms = EnvRooms(len(spots), device)
  rooms.spot.assign(spots.astype(np.int32))
  rooms.origin.assign(pool.spot_points.numpy()[spots])
  linear = wp.zeros(shape, dtype=wp.vec3h, device=device)
  active = wp.ones(len(spots), dtype=wp.int32, device=device)
  draw_room(
    pool,
    rooms,
    wp.array(position.astype(np.float32), dtype=wp.vec3, device=device),
    wp.array(rotation.astype(np.float32), dtype=wp.mat33, device=device),
    wp.array(np.float32([mount.fovy]), device=device),
    _NoForeground(shape, device),
    active,
    linear,
  )
  out = wp.zeros(shape, dtype=wp.uint32, device=device)
  pack_srgb(linear, active, out)
  images = out.numpy().view(np.uint8).reshape(*shape, 4)[..., :3]

  difference = np.abs(images.astype(int) - reference)
  worst = min(psnr(a, b) for a, b in zip(images, reference, strict=True))
  wrong = (difference.max(-1) > 40).mean()
  print(f"{pack.name}: {psnr(images, reference):.1f} dB over {len(spots)} views")
  print(f"worst view {worst:.1f} dB, {wrong:.1%} of the pixels wrong by more than 40")

  scaled = np.minimum(3 * difference, 255).astype(np.uint8)
  rows = np.concatenate([reference, images, scaled], 2)  # one view to a row
  half = len(rows) // 2  # two columns of views
  sheet = np.concatenate([np.concatenate(rows[:half]), np.concatenate(rows[half:])], 1)
  Image.fromarray(sheet).save(cfg.out)


if __name__ == "__main__":
  report(tyro.cli(ReportCfg))
