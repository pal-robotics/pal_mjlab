"""What a packing policy sees: scanned rooms through the upper torso camera, as patches."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import SensorCfg

from pal_mjlab.photoreal.encoder import PatchEncoder
from pal_mjlab.photoreal.randomize import randomize_look
from pal_mjlab.photoreal.sensor import (
  PhotorealCamera,
  PhotorealCameraCfg,
  PhotorealImages,
)
from pal_mjlab.tasks.manipulation.eurobox.events import (
  eurobox_materials,
  randomize_label,
)
from pal_mjlab.tasks.manipulation.packing.late import LatePictures
from pal_mjlab.tasks.manipulation.packing.scene import CRATE_ENTITIES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

CAMERA = "camera"
_DATA = "PAL_PHOTOREAL_DATA"
"""The environment variable that names the folder with `scans` and `backbones`."""


def _find(given: str, usual: str) -> Path:
  """The folder or file that was given, or where it usually is."""
  if given:
    return Path(given)
  if _DATA not in os.environ:
    raise ValueError(f"give the path of {usual}, or set {_DATA} to the folder it is in")
  return Path(os.environ[_DATA]) / usual


def read_rooms(path: Path, for_testing: bool = False) -> tuple[str, ...]:
  """The folders of scene packs that a file lists, one in each line, from its own folder.

  Unless this is `for_testing`, there has to be a `test_rooms.txt` beside it, and the rooms
  in that are refused: the policy is judged in them, so it must never have seen them.
  """
  rooms = path.read_text().split()
  kept = path.with_name("test_rooms.txt")
  if not for_testing:
    if not kept.is_file():
      raise ValueError(
        f"{kept} is missing, so nobody knows which rooms are kept for testing. If there "
        "are none, make an empty file"
      )
    unseen = {Path(room).parts[0] for room in kept.read_text().split()}
    wrong = [room for room in rooms if unseen.intersection(Path(room).parts)]
    if wrong:
      raise ValueError(
        f"{path} would train in rooms that are kept for testing: {wrong}"
      )
  return tuple(str(path.parent / room) for room in rooms)


class PackingCamera(PhotorealCamera):
  """Its images come in some time after they are drawn. `data` has those that have come in.

  Args:
    delay: seconds. Every robot draws its usual delay from this range for each episode.
    delay_spread: seconds. How much later or earlier than usual each image comes in at most.
  """

  def __init__(
    self, cfg: PhotorealCameraCfg, delay: tuple[float, float], delay_spread: float
  ) -> None:
    super().__init__(cfg)
    self._range, self._spread = delay, delay_spread

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    num_envs, height, width = self._images.shape
    most = math.ceil((self._range[1] + self._spread) / self.cfg.period) + 1
    self._late = LatePictures(num_envs, (height, width, 3), most, device)
    self._usual = torch.zeros(num_envs, device=device)
    self._delay = torch.zeros(num_envs, device=device)
    """Of the next image that is drawn."""

  @property
  def new(self) -> torch.Tensor:
    """(num_envs,) whose image came in at this very step. To be asked after `data`."""
    return self._late.new

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    env_ids = slice(None) if env_ids is None else env_ids
    self._late.forget(env_ids)
    if self._range[1] > 0:  # else the dice are left alone, for the same looks as ever
      env_ids = torch.arange(len(self._usual), device=self._device)[env_ids]
      low, high = self._range
      self._usual[env_ids] = low + (high - low) * self.dice.roll(env_ids, 1)[:, 0]
      self._draw_delay(env_ids)

  def update(self, dt: float) -> None:
    drawn = self._drawn.nonzero()[:, 0]
    super().update(dt)
    self._late.wait(dt)
    if self._range[1] > 0 and len(drawn) > 0:
      self._draw_delay(drawn)

  def _draw_delay(self, env_ids: torch.Tensor) -> None:
    aside = self._spread * (2 * self.dice.roll(env_ids, 1)[:, 0] - 1)
    self._delay[env_ids] = (self._usual[env_ids] + aside).clamp(min=0)

  def _compute_data(self) -> PhotorealImages:
    rgb = super()._compute_data().rgb
    drawn = self._drawn.nonzero()[:, 0]
    self._late.send(rgb[drawn], drawn, self._delay[drawn])
    self._late.receive()
    return PhotorealImages(rgb=self._late.seen)


@dataclass
class PackingCameraCfg(SensorCfg):
  """The camera of the packing task. Its folders are looked for when it is built."""

  name: str = CAMERA
  rooms: str = ""
  """A list for `read_rooms`. By default `scans/training_rooms.txt`."""
  textures: str = ""
  """What table and box can be made of. By default `scans/textures`."""
  for_testing: bool = False
  """Whether rooms that are kept for testing may be shown."""
  num_spots: int = 128
  """Most places to hold in GPU memory, 33 MB each."""
  period: float = 0.1
  delay: tuple[float, float] = (0.0, 0.0)
  """Seconds from an image to the policy, as in `PackingCamera`."""
  delay_spread: float = 0.0
  """The same."""

  def build(self) -> PackingCamera:
    if 2 * self.delay_spread >= self.period:
      raise ValueError(
        f"with a delay_spread of {self.delay_spread} s, images that are taken every "
        f"{self.period} s could overtake each other"
      )
    rooms = _find(self.rooms, "scans/training_rooms.txt")
    return PackingCamera(
      PhotorealCameraCfg(
        name=self.name,
        packs=read_rooms(rooms, self.for_testing),
        textures=str(_find(self.textures, "scans/textures")),
        num_spots=self.num_spots,
        period=self.period,
      ),
      self.delay,
      self.delay_spread,
    )


class Patches:
  """Observation term: what the frozen encoder makes of each robot's newest image,
  (n, patches, size) in float16. Images are encoded once, when they come in.

  Parameters: `backbone`, the folder of DINOv3's weights, by default
  `backbones/dinov3_vits16`.
  """

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv) -> None:
    folder = _find(cfg.params["backbone"], "backbones/dinov3_vits16")
    self.encoder = PatchEncoder(folder, device=env.device)
    shape = (env.num_envs, self.encoder.num_patches, self.encoder.dim)
    self._patches = torch.zeros(shape, dtype=torch.float16, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, backbone: str) -> torch.Tensor:
    del backbone
    camera = env.scene[CAMERA]
    rgb = camera.data.rgb
    new = camera.new.nonzero()[:, 0]
    if len(new) > 0:
      self._patches[new] = self.encoder(rgb[new])
    return self._patches


def image_is_new(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 1) whether the newest image came in at this very step."""
  camera = env.scene[CAMERA]
  _ = camera.data  # draws what is due
  return camera.new[:, None]


def look_events() -> dict[str, EventTermCfg]:
  """Reset events: another room, light, camera and other materials in every episode."""
  seen = {"sensor_name": CAMERA}
  materials = {
    "table/top": "table",
    "table/legs": "",
    "box/paint": "photoreal_Cardboard.*",
    "robot/photoreal_.*": "",
  }
  for name in CRATE_ENTITIES:
    materials |= eurobox_materials(name)
  label, look = (
    {**seen, "entity_name": CRATE_ENTITIES},
    {**seen, "materials": materials},
  )
  return {
    "label": EventTermCfg(func=randomize_label, mode="reset", params=label),
    "look": EventTermCfg(func=randomize_look, mode="reset", params=look),
  }
