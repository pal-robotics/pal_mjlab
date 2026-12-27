"""A camera for mjlab scenes that sees the simulation inside scanned rooms."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mjlab.sensor import Sensor, SensorCfg

from pal_mjlab.photoreal.camera_model import CameraModel
from pal_mjlab.photoreal.camera_mount import TORSO_D435I, CameraMount
from pal_mjlab.photoreal.dice import EnvDice
from pal_mjlab.photoreal.light import PEAK
from pal_mjlab.photoreal.materials import add_library
from pal_mjlab.photoreal.motion import PixelMotion
from pal_mjlab.photoreal.room import EnvRooms, Group, RoomPool, draw_room
from pal_mjlab.photoreal.scene_pack import HEADINGS
from pal_mjlab.photoreal.shadows import SceneShadows

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

  from pal_mjlab.photoreal.foreground import Foreground


@dataclass
class PhotorealCameraCfg(SensorCfg):
  mount: CameraMount = TORSO_D435I
  packs: tuple[str, ...] = ()
  """Folders of scene packs."""
  groups: tuple[Group, ...] = ()
  """Which of them are one background, and how often each background comes up. Without any,
  all places are equally likely."""
  num_spots: int = 128
  """Most places to hold in GPU memory, 33 MB each."""
  textures: str = ""
  """A folder of textures that tables and objects can wear, as `add_library` reads it."""
  period: float = 0.04
  """Seconds between images; 0 draws at every step."""
  seed: int | None = None
  """Of the camera's noise and of what each environment draws. None is torch's own."""
  foreground: "Callable[..., Foreground] | None" = None
  """What draws the simulation. None is `RaywarpForeground`."""

  def build(self) -> "PhotorealCamera":
    return PhotorealCamera(self)


@dataclass
class PhotorealImages:
  rgb: torch.Tensor
  """uint8 sRGB (num_envs, height, width, 3). The next image overwrites it."""


class PhotorealCamera(Sensor[PhotorealImages]):
  """The simulated part of each image is drawn first, then the room around it.

  It needs `randomize_look` or `randomize_room` among the reset events, to choose where each
  environment stands.
  mjlab's own renderer is not involved.
  """

  def __init__(self, cfg: PhotorealCameraCfg) -> None:
    super().__init__()
    self.cfg = cfg
    self.camera_id = -1
    self._foreground: Foreground | None = None
    self._uses: dict[str, list[str]] = {}
    self._dyed: list[str] = []
    self.materials: dict[str, torch.Tensor] = {}
    """For each use, such as "table", the numbers of the materials that suit it."""

  def edit_spec(self, scene_spec: mujoco.MjSpec, entities: "dict[str, Entity]") -> None:
    del entities
    self.cfg.mount.add_to(scene_spec)
    if self.cfg.textures:
      self._uses, self._dyed = add_library(scene_spec, Path(self.cfg.textures))

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    mount = self.cfg.mount
    self._mj_model = mj_model
    # mjlab hands out wrappers whose arrays are torch tensors.
    self._model: mjwarp.Model = getattr(model, "struct", model)
    self._data: mjwarp.Data = getattr(data, "struct", data)
    self._device = device
    self.camera_id = mj_model.camera(mount.name).id

    self.materials = {
      use: torch.tensor([mj_model.material(n).id for n in names], device=device)
      for use, names in self._uses.items()
    }

    self.dyed = torch.zeros(mj_model.nmat, dtype=torch.bool, device=device)
    """Which materials come in any colour."""
    self.dyed[[mj_model.material(name).id for name in self._dyed]] = True

    num_envs = self._data.nworld
    self.pool = RoomPool(self.cfg.packs, self.cfg.num_spots, device, self.cfg.groups)
    print(f"[INFO] The camera's rooms: {self.pool.summary}")
    self.rooms = EnvRooms(num_envs, device)
    shape = (num_envs, mount.height, mount.width)
    self._linear = wp.zeros(shape, dtype=wp.vec3h, device=device)
    self._images = wp.zeros(shape, dtype=wp.uint32, device=device)
    size = (mount.height, mount.width)
    seed = torch.initial_seed() if self.cfg.seed is None else self.cfg.seed
    self.dice = EnvDice(num_envs, device, seed)
    self.model = CameraModel(num_envs, device, seed % 2**31)
    self.room_distance: wp.array | None = None
    scene = (mj_model, self._model, self._data)
    self._shadows = SceneShadows(*scene, *size)
    self._motion = PixelMotion(*scene, self.camera_id, *size)
    # Seconds since the last image. Environments start, and restart, without one.
    self._age = torch.full((num_envs,), torch.inf, device=device)
    self._drawn = torch.zeros(num_envs, dtype=torch.bool, device=device)
    # What `place` asked for, until the next image shows where the robot really is.
    self._heading = torch.zeros(num_envs, device=device)
    self._floor = torch.zeros(num_envs, device=device)
    self._strength = torch.ones(num_envs, device=device)
    self._turn = torch.zeros((num_envs, 2), device=device)
    self._found: dict[str, torch.Tensor] = {}
    self._to_place = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self._to_light = torch.ones(num_envs, dtype=torch.bool, device=device)
    self._half_step = 0.5 * mj_model.opt.timestep
    self._started = False

  @property
  def foreground(self) -> "Foreground":
    """Built when it is first needed, once the scene is in place."""
    if self._foreground is None:
      build = self.cfg.foreground
      if build is None:
        from pal_mjlab.photoreal.foreground import RaywarpForeground

        build = RaywarpForeground
      self._foreground = build(
        self._mj_model, self._model, self._data, self.cfg.mount, self.pool.lights
      )
    return self._foreground

  @property
  def velocity(self) -> wp.array:
    """How fast each pixel moves, vec2h pixels per second, if any exposure takes time."""
    return self._motion.velocity

  def place(
    self,
    env_ids: torch.Tensor,
    spot: torch.Tensor,
    heading: torch.Tensor,
    env_origins: torch.Tensor | None = None,
  ) -> None:
    """Stand environments on a spot, with the camera looking along a heading of the room.

    It happens at their next image. The pose that the robot has by then is the one that
    counts, however a reset has moved and turned it. `env_origins` (num_envs, 3) give the
    height of the floor, and may be left out where it is 0 or has not changed.
    """
    wp.to_torch(self.rooms.spot)[env_ids] = spot.to(torch.int32)
    self._heading[env_ids] = heading.to(torch.float32)
    if env_origins is not None:
      self._floor[env_ids] = env_origins[env_ids, 2]
    self._to_place[env_ids] = True

  def align(
    self,
    env_ids: torch.Tensor,
    spot: torch.Tensor,
    origin: torch.Tensor,
    turn: torch.Tensor,
  ) -> None:
    """Show environments a spot's room where it belongs, whatever the camera looks at.

    `origin` (len(env_ids), 3) is where the room's own origin is in the world, and `turn` how
    far the room is turned about the vertical there, radians to the left.
    """
    points = wp.to_torch(self.pool.spot_points)[spot.long()]
    x, y, z = points.unbind(1)
    cos, sin = turn.cos(), turn.sin()
    way = torch.stack([cos * x - sin * y, sin * x + cos * y, z], 1)
    wp.to_torch(self.rooms.spot)[env_ids] = spot.to(torch.int32)
    wp.to_torch(self.rooms.yaw)[env_ids] = -turn.to(torch.float32)
    wp.to_torch(self.rooms.origin)[env_ids] = (origin + way).to(torch.float32)
    self._to_place[env_ids] = False
    self._to_light[env_ids] = True

  def swap(self, packs: Sequence[str | Path]) -> None:
    """Show other rooms, for more of them than the GPU can hold.

    Every environment has to be reset afterwards, so the time for it is between iterations.
    It takes seconds, since raywarp cannot change its lights and has to start again.
    """
    if self._foreground is not None:
      self._foreground.close()
      self._foreground = None
    # PyTorch holds on to memory that it no longer uses, which Warp needs now.
    torch.cuda.empty_cache()
    self.pool.load(packs)
    self.rooms.spot.fill_(-1)
    self.reset()

  def set_main_light(
    self, env_ids: torch.Tensor, strength: torch.Tensor, turn: torch.Tensor
  ) -> None:
    """Change the main light of the room, from the next image on.

    Args:
      strength: (len(env_ids),) what it is multiplied with, except in the scanned room.
      turn: (len(env_ids), 2) radians to the left and upwards, for the shadows too.
    """
    self._strength[env_ids] = strength
    self._turn[env_ids] = turn
    self._to_light[env_ids] = True

  def find_materials(self, pattern: str) -> torch.Tensor:
    """The numbers of the model's materials whose whole name matches."""
    if pattern not in self._found:
      names = [self._mj_model.material(i).name for i in range(self._mj_model.nmat)]
      found = [i for i, name in enumerate(names) if re.fullmatch(pattern, name)]
      if not found:
        raise ValueError(f"no material matches '{pattern}': there are {names}")
      self._found[pattern] = torch.tensor(found, device=self._device)
    return self._found[pattern]

  def set_materials(
    self,
    env_ids: torch.Tensor,
    changed: torch.Tensor,
    like: torch.Tensor,
    tint: torch.Tensor | None = None,
  ) -> None:
    """Make materials look like others in these environments, as in `Foreground`."""
    self.foreground.set_materials(env_ids, changed, like, tint)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._started = True
    env_ids = slice(None) if env_ids is None else env_ids
    self._age[env_ids] = torch.inf
    self._drawn[env_ids] = False

  def spread(self, share: torch.Tensor) -> None:
    """Let this share, (num_envs,) from 0 to 1, of the time to the next image be over, as it
    comes about by itself once robots have started again at different times."""
    self._age[:] = share * self.cfg.period

  def update(self, dt: float) -> None:
    super().update(dt)
    # Here and not when the image is read, so that reading it twice draws the same one.
    self.model.keep(self._drawn)
    self._age[self._drawn] = 0.0
    self._drawn[:] = False
    self._age += dt

  def _compute_data(self) -> PhotorealImages:
    due = self._age >= self.cfg.period - self._half_step
    # mjlab reads every observation once before the first reset, only for its shape.
    ids = (due & self._started).nonzero()[:, 0]
    if len(ids) > 0:
      if (wp.to_torch(self.rooms.spot)[ids] < 0).any():
        raise RuntimeError(
          f"camera '{self.cfg.name}' has environments without a room: add randomize_look "
          "or randomize_room to the reset events, and reset them all after a swap"
        )
      self._place_now(torch.nonzero(due & self._to_place).flatten())
      self._light_now(torch.nonzero(due & self._to_light).flatten())
      # Every part works on these alone: resets bring a few images at almost every step.
      chosen = wp.from_torch(ids.to(torch.int32))
      self.foreground.draw(chosen)
      cameras, self.room_distance = draw_room(
        self.pool,
        self.rooms,
        self._data.cam_xpos[:, self.camera_id],
        self._data.cam_xmat[:, self.camera_id],
        self._model.cam_fovy[:, self.camera_id],
        self.foreground,
        chosen,
        self._linear,
        shadows=self._shadows,
        peak=PEAK,
      )
      moves = None
      if (self.model.exposure_time > 0).any():
        seen = (cameras, self.foreground, self.room_distance, chosen)
        moves = self._motion.measure(*seen)
      self.model.expose(self._linear, moves, self._age, chosen, self._images)
      self._drawn |= due
    height, width = self._images.shape[1:]
    channels = wp.to_torch(self._images).view(torch.uint8)
    return PhotorealImages(rgb=channels.view(-1, height, width, 4)[..., :3])

  def _place_now(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    position = wp.to_torch(self._data.cam_xpos)[env_ids, self.camera_id]
    # From the right-hand side, which is level even if the camera looks straight down.
    right = wp.to_torch(self._data.cam_xmat)[env_ids, self.camera_id, :, 0]
    looks = torch.atan2(right[:, 0], -right[:, 1])
    wp.to_torch(self.rooms.yaw)[env_ids] = self._heading[env_ids] - looks
    wp.to_torch(self.rooms.origin)[env_ids] = torch.cat(
      [position[:, :2], self._floor[env_ids, None]], 1
    )
    self._to_place[env_ids] = False
    self._to_light[env_ids] = True

  def _light_now(self, env_ids: torch.Tensor) -> None:
    """Light the simulation with the room.

    A room's yaw turns the simulation into the room, so the light turns the other way.
    """
    if len(env_ids) == 0:
      return
    spot = wp.to_torch(self.rooms.spot)[env_ids]
    yaw, turn = wp.to_torch(self.rooms.yaw)[env_ids], self._turn[env_ids]
    x, y, z = wp.to_torch(self.pool.light_table.towards)[spot.long()].unbind(1)
    left, up = torch.atan2(y, x) + turn[:, 0], torch.asin(z.clamp(-1, 1))
    # Up to straight above, and not under the table's horizon unless it was there.
    up = torch.minimum(up + turn[:, 1], torch.full_like(up, torch.pi / 2))
    up = torch.maximum(up, torch.minimum(torch.asin(z.clamp(-1, 1)), up * 0 + 0.09))
    level = torch.cos(up)
    towards = torch.stack(
      [level * torch.cos(left), level * torch.sin(left), torch.sin(up)], 1
    )
    wp.to_torch(self.rooms.towards)[env_ids] = towards
    strength = self._strength[env_ids]
    self.foreground.set_environment(env_ids, spot, -yaw, strength, towards)
    self._to_light[env_ids] = False


def randomize_room(
  env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, sensor_name: str
) -> None:
  """Reset event: stand each environment somewhere else, facing a free square metre."""
  camera = env.scene[sensor_name]
  assert isinstance(camera, PhotorealCamera)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) > 0:
    every = torch.ones(camera.pool.num_spots, dtype=torch.bool, device=env.device)
    stand_anywhere(env, env_ids, camera, every)


def stand_anywhere(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor,
  camera: PhotorealCamera,
  allowed: torch.Tensor,
) -> None:
  """Stand each of these environments on one of the spots that are `allowed`, (num_spots,),
  facing a free square metre."""
  which, where, aside = camera.dice.roll(env_ids, 3).unbind(1)
  edges = camera.pool.chances(allowed).cumsum(0)
  spot = torch.searchsorted(edges / edges[-1], which.contiguous(), right=True)
  clear = camera.pool.clear_headings[spot].cumsum(1)
  heading = (clear > (where * clear[:, -1])[:, None]).int().argmax(1)
  turn = heading + aside - 0.5
  camera.place(env_ids, spot, turn * 2 * np.pi / HEADINGS, env.scene.env_origins)
