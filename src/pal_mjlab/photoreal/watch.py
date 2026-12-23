"""Watch the simulation in the browser, and live what Kangaroo's camera makes of it.

python -m pal_mjlab.photoreal.watch

mjlab's `play` opens the same viewer, but it only shows pictures of mjlab's own cameras.
"""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
import viser
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import ViserPlayViewer

from pal_mjlab.photoreal.demo_env import demo_env_cfg

_ENLARGE = 3
"""Times the size that the policy sees."""


@dataclass
class WatchCfg:
  scans: tyro.conf.Positional[Path] = Path("../../scans")
  """The folder with a scene pack in */pack for each room, and maybe `textures`."""
  num_spots: int = 32
  """Most places in the rooms to choose from, 33 MB of GPU memory each."""
  seed: int = 0
  """The same one always shows the same scenes, in the same order."""
  device: str = "cuda:0"


class Sway:
  """Turns the waist slowly from side to side, so that there is something to watch."""

  def __init__(self, env: RslRlVecEnvWrapper) -> None:
    self._env = env.unwrapped
    names = self._env.action_manager.get_term("joint_pos").target_names
    self._waist = names.index("pelvis_2_joint")

  def __call__(self, obs) -> torch.Tensor:
    del obs
    env = self._env
    action = torch.zeros_like(env.action_manager.action)
    seconds = env.episode_length_buf * env.step_dt
    action[:, self._waist] = 0.2 * torch.sin(2 * math.pi / 6 * seconds)
    return action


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
  packs = tuple(map(str, sorted(cfg.scans.glob("*/pack"))))
  if not packs:
    raise FileNotFoundError(f"no scene packs in {cfg.scans.resolve()}/*/pack")
  textures = cfg.scans / "textures"
  env_cfg = demo_env_cfg(1, packs, str(textures) if textures.is_dir() else "")
  env_cfg.scene.sensors[0].num_spots = cfg.num_spots
  env_cfg.scene.entities["robot"] = _held(env_cfg.scene.entities["robot"])
  env_cfg.terminations.clear()
  env_cfg.seed = cfg.seed
  return env_cfg


def _held(robot: EntityCfg) -> EntityCfg:
  """Nothing balances the robot, so its pelvis hangs in the air where it starts."""

  def spec_fn() -> mujoco.MjSpec:
    spec = robot.spec_fn()
    spec.delete(spec.joint("origin"))
    # mjlab puts it on a base of its own, which it moves to the initial position.
    spec.body("base_link").pos = (0, 0, 0)
    return spec

  return replace(robot, spec_fn=spec_fn)


def main(cfg: WatchCfg) -> None:
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(watch_env_cfg(cfg), cfg.device))
  PictureViewer(env, Sway(env)).run()
  env.close()


if __name__ == "__main__":
  main(tyro.cli(WatchCfg))
