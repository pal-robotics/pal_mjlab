"""Turn a splat scan into a scene pack.

python -m pal_mjlab.photoreal.bake_scene SCAN.ply --out FOLDER --name N --source S --licence L
"""

from dataclasses import dataclass
from pathlib import Path

import tyro

from pal_mjlab.photoreal.scene_pack import make_pack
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


def bake_scene(cfg: BakeSceneCfg) -> None:
  splats = load_splats(cfg.scan)
  pack = make_pack(splats, cfg.name, cfg.source, cfg.licence, spots=cfg.spots)
  pack.save(cfg.out)
  flat = flat_on_floor(splats, pack.floor_z)
  print(f"{cfg.name}: {len(splats.position):,} splats, floor at {pack.floor_z:.3f} m")
  print(f"{len(pack.spot_xy)} of {cfg.spots} spots found, saved in {cfg.out}")
  print(f"{flat:.0%} of the splats on the floor lie flat")
  if flat < 0.5:
    print("WARNING: splats on the floor are not flat: wrong rotation order or up axis?")


if __name__ == "__main__":
  bake_scene(tyro.cli(BakeSceneCfg))
