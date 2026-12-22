"""Look at Kangaroo at its table, through the camera sensor, in many rooms.

python -m pal_mjlab.photoreal.look PACK [PACK ...] --out grid.png
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from mjlab.scene import Scene
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation
from PIL import Image

from pal_mjlab.photoreal.demo_scene import manipulation_scene_cfg, write_default_state
from pal_mjlab.photoreal.scene_pack import HEADINGS
from pal_mjlab.photoreal.sensor import PhotorealCameraCfg


@dataclass
class LookCfg:
  packs: tyro.conf.Positional[tuple[Path, ...]]
  out: Path
  textures: Path | None = None
  """What tables and boxes are made of. Without it they are plain."""
  rows: int = 4
  columns: int = 4
  enlarge: int = 2
  """Times the size that the policy sees."""
  seed: int = 0
  device: str = "cuda:0"


def look(cfg: LookCfg) -> np.ndarray:
  """Draw one image per environment, each in the next place, as one (h, w, 3) grid."""
  count, device = cfg.rows * cfg.columns, cfg.device
  packs, textures = tuple(map(str, cfg.packs)), str(cfg.textures or "")
  sensor = PhotorealCameraCfg(name="camera", packs=packs, textures=textures)
  scene = Scene(manipulation_scene_cfg(count, (sensor,)), device)
  sim_cfg = SimulationCfg(nconmax=100, njmax=500)
  sim = Simulation(count, sim_cfg, scene.compile(), device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  scene.reset()
  write_default_state(scene, sim)

  camera = scene["camera"]
  torch.manual_seed(cfg.seed)
  environments = torch.arange(count, device=device)
  spot = environments % camera.pool.num_spots
  heading = torch.multinomial(camera.pool.clear_headings[spot].float(), 1).flatten()
  camera.place(environments, spot, heading * 2 * np.pi / HEADINGS, scene.env_origins)
  for use, name in (("table", "table/wood"), ("box", "cube/paint")) if textures else ():
    choice = camera.materials[use]
    like = choice[torch.randint(len(choice), (count, 1), device=device)]
    changed = torch.tensor([sim.mj_model.material(name).id], device=device)
    camera.set_materials(environments, changed, like)
  images = camera.data.rgb.cpu().numpy()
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
