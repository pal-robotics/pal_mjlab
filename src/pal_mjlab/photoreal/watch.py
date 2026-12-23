"""Watch the simulation in the browser, and live what Kangaroo's camera makes of it.

python -m pal_mjlab.photoreal.watch

mjlab's `play` opens the same viewer, but it only shows pictures of mjlab's own cameras.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import tyro
import viser
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import ViserPlayViewer

from pal_mjlab.photoreal.demo_env import TableRanges, demo_env_cfg
from pal_mjlab.tasks.manipulation.mdp.motions import MotionPlayer

_ENLARGE = 3
"""Times the size that the policy sees."""
Bake = Literal["pack_low_clean", "pack_low", "pack"]
_LOW_TABLE = TableRanges(height=(0.47, 0.47), box_side=(0.05, 0.1))
"""Low enough for the arms to move over it and what is on it."""


@dataclass
class WatchCfg:
  scans: tyro.conf.Positional[Path] = Path("../../scans")
  """The folder with a folder for each room, and maybe `textures`."""
  bake: Bake = "pack_low"
  """Which scene pack of each room: for a robot that crouches, without the smeared views
  or with them, or for one that stands. A room without it shows the next in this order."""
  motions: Path = Path("../../paradito_lejitos_benchmark")
  """The motion library that the robot plays, clip after clip."""
  clips: tuple[str, ...] = ("synth_carry_21021", "synth_sweep_46007")
  """Both keep off the table, and the second turns the waist. With none it plays all."""
  base_height: float | None = 0.64
  """Metres. A crouch, to see more of the table. With None it is each clip's own."""
  controller: str = "wbc_v2009"
  """What balances the robot: an upper-body head of supermimic, by name or folder."""
  num_spots: int = 32
  """Most places in the rooms to choose from, 33 MB of GPU memory each."""
  seed: int = 0
  """The same one always shows the same scenes, in the same order."""
  device: str = "cuda:0"


class PictureViewer(ViserPlayViewer):
  """mjlab's viewer, with the camera's picture in a panel of its own."""

  def setup(self) -> None:
    super().setup()
    panel = self._server.gui.add_panel()
    with panel.add_tab("Torso camera", icon=viser.Icon.CAMERA):
      self.picture = self._server.gui.add_image(self._enlarged(), format="png")
    panel.dock_left()
    panel.set_width(self.picture.image.shape[1] + 30)

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    image = self._enlarged()
    if not np.array_equal(image, self.picture.image):
      self.picture.image = image

  def _enlarged(self) -> np.ndarray:
    image = self.env.unwrapped.scene["camera"].data.rgb[0].cpu().numpy()
    return image.repeat(_ENLARGE, 0).repeat(_ENLARGE, 1)


def watch_env_cfg(cfg: WatchCfg) -> ManagerBasedRlEnvCfg:
  """The demo's environment, once, until it is reset by hand."""
  bakes = get_args(Bake)
  rooms: dict[Path, str] = {}
  for bake in bakes[bakes.index(cfg.bake) :]:
    for pack in sorted(cfg.scans.glob(f"*/{bake}")):
      rooms.setdefault(pack.parent, str(pack))
  packs = tuple(rooms[room] for room in sorted(rooms))
  if not packs:
    raise FileNotFoundError(f"no scene packs in {cfg.scans.resolve()}/*/{cfg.bake}")
  textures = cfg.scans / "textures"
  env_cfg = demo_env_cfg(
    1,
    packs,
    str(textures) if textures.is_dir() else "",
    table=_LOW_TABLE,
    controller=cfg.controller,
  )
  env_cfg.scene.sensors[0].num_spots = cfg.num_spots
  env_cfg.terminations.clear()
  env_cfg.seed = cfg.seed
  return env_cfg


def main(cfg: WatchCfg) -> None:
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(watch_env_cfg(cfg), cfg.device))
  player = MotionPlayer(env.unwrapped, cfg.motions, cfg.clips, cfg.base_height)
  PictureViewer(env, player).run()
  env.close()


if __name__ == "__main__":
  main(tyro.cli(WatchCfg))
