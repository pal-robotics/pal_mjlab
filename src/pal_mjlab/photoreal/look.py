"""Look at Kangaroo at its table, through its camera, in many rooms.

python -m pal_mjlab.photoreal.look PACK [PACK ...] --textures FOLDER --out grid.png
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from mjlab.envs import ManagerBasedRlEnv
from PIL import Image

from pal_mjlab.photoreal.demo_env import VARIED_TABLE, demo_env_cfg
from pal_mjlab.photoreal.randomize import UNCHANGED, VARIED


@dataclass
class LookCfg:
  packs: tyro.conf.Positional[tuple[Path, ...]]
  out: Path
  textures: Path | None = None
  """What tables and boxes are made of. Without it they are plain."""
  varied: bool = True
  """Another table, light and camera in every image, and not only another room."""
  rows: int = 4
  columns: int = 4
  enlarge: int = 2
  """Times the size that the policy sees."""
  seed: int = 0
  device: str = "cuda:0"


def look(cfg: LookCfg) -> np.ndarray:
  """Draw one image per environment, as one (h, w, 3) grid."""
  env_cfg = demo_env_cfg(
    cfg.rows * cfg.columns,
    tuple(map(str, cfg.packs)),
    str(cfg.textures or ""),
    VARIED if cfg.varied else UNCHANGED,
    VARIED_TABLE if cfg.varied else None,
  )
  env_cfg.seed = cfg.seed
  env = ManagerBasedRlEnv(env_cfg, cfg.device)
  env.reset()
  images = env.scene["camera"].data.rgb.cpu().numpy()
  height, width = images.shape[1:3]
  grid = images.reshape(cfg.rows, cfg.columns, height, width, 3)
  return grid.swapaxes(1, 2).reshape(cfg.rows * height, cfg.columns * width, 3)


def main(cfg: LookCfg) -> None:
  grid = Image.fromarray(look(cfg))
  size = (grid.width * cfg.enlarge, grid.height * cfg.enlarge)
  grid.resize(size, Image.Resampling.NEAREST).save(cfg.out)
  print(f"{cfg.rows * cfg.columns} environments, saved in {cfg.out}")


if __name__ == "__main__":
  main(tyro.cli(LookCfg))
