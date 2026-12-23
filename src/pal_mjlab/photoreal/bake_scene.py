"""Turn a splat scan into a scene pack.

python -m pal_mjlab.photoreal.bake_scene SCAN.ply --out FOLDER --name N --source S --licence L
"""

from dataclasses import dataclass
from pathlib import Path

import tyro

from pal_mjlab.photoreal.scene_pack import CAMERA_HEIGHT, HEIGHT_SPREAD, make_pack
from pal_mjlab.photoreal.splats import flat_on_floor, load_splats


@dataclass
class BakeSceneCfg:
  scan: tyro.conf.Positional[Path]
  """Splat PLY, in metres and with z up."""
  out: Path
  """Folder of the scene pack."""
  name: str
  source: str
  """Where the scan comes from."""
  licence: str
  spots: int = 8
  camera_height: float = CAMERA_HEIGHT
  """Middle of the heights that the camera will see the room from, metres."""
  height_spread: float = HEIGHT_SPREAD
  """How far above and below it the panoramas are. 1.26 and 0.17 suit a robot that
  crouches, from 1.09 to 1.43 m. Holes are only looked for from the middle."""


def bake_scene(cfg: BakeSceneCfg) -> None:
  splats = load_splats(cfg.scan)
  pack = make_pack(
    splats,
    cfg.name,
    cfg.source,
    cfg.licence,
    cfg.camera_height,
    cfg.spots,
    cfg.height_spread,
  )
  pack.save(cfg.out)
  flat = flat_on_floor(splats, pack.floor_z)
  print(f"{cfg.name}: {len(splats.position):,} splats, floor at {pack.floor_z:.3f} m")
  print(f"{len(pack.spot_xy)} of {cfg.spots} spots found, saved in {cfg.out}")
  print(f"{flat:.0%} of the splats on the floor lie flat")


if __name__ == "__main__":
  bake_scene(tyro.cli(BakeSceneCfg))
