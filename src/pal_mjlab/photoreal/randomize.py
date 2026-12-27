"""How different one environment looks from the next."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from pal_mjlab.photoreal.sensor import PhotorealCamera, randomize_room

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

Range = tuple[float, float]


@dataclass(frozen=True)
class PhotorealRanges:
  """What each quantity is drawn from, evenly, or evenly in stops where it multiplies."""

  light_strength: Range = (0.4, 2.5)
  """Times the main light of the room, on robot, table and objects."""
  light_turn: Range = (-15.0, 15.0)
  """Degrees, sideways and upwards."""
  automatic_exposure: bool = True
  exposure_bias: Range = (-0.7, 0.7)
  """Stops."""
  white_balance: Range = (4000.0, 6500.0)
  """The light in kelvin that the camera takes for white, against a scan taken at 5,000."""
  shot_noise: Range = (0.0, 0.0006)
  """Variance per linear light."""
  read_noise: Range = (0.0, 0.002)
  """Standard deviation in the dark, linear."""
  blur: Range = (0.3, 0.7)
  """Standard deviation, pixels."""
  exposure_time: Range = (0.004, 0.033)
  """Seconds."""
  tone: Range = (-0.1, 0.5)
  camera_shift: Range = (-0.01, 0.01)
  """Metres along each axis, from where the camera should be mounted."""
  camera_turn: Range = (-2.0, 2.0)
  """Degrees about each axis."""
  zoom: Range = (0.98, 1.02)
  """Times the field of view."""
  materials: bool = True
  """Whether tables and objects change their material."""
  colour: Range = (0.6, 1.0)
  """Times the colour of a material from the folder of textures."""
  own_colour: Range = (0.6, 1.7)
  """Times the colour of a material that keeps its look, such as the robot's."""


VARIED = PhotorealRanges()
UNCHANGED = PhotorealRanges(
  light_strength=(1, 1),
  light_turn=(0, 0),
  automatic_exposure=False,
  exposure_bias=(0, 0),
  white_balance=(5000, 5000),
  shot_noise=(0, 0),
  read_noise=(0, 0),
  blur=(0, 0),
  exposure_time=(0, 0),
  tone=(0, 0),
  camera_shift=(0, 0),
  camera_turn=(0, 0),
  zoom=(1, 1),
  materials=False,
  colour=(1, 1),
  own_colour=(1, 1),
)
"""Only the room changes. `replace(UNCHANGED, ...)` tells what a single quantity is worth."""


@requires_model_fields("cam_pos", "cam_quat", "cam_fovy")
def randomize_look(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  sensor_name: str,
  ranges: PhotorealRanges = VARIED,
  materials: dict[str, str] | None = None,
  enter: "Callable[[ManagerBasedRlEnv, torch.Tensor, str], None]" = randomize_room,
) -> None:
  """Reset event: another room, light, camera and other materials for each environment.

  Args:
    materials: for the names of materials (regular expressions), what they are for, such as
      "table": they become any of the sensor's materials for that. If the sensor has none,
      it is a pattern of names too, for an object that brings its own choice. "" keeps their
      look and changes their brightness. Each needs an object of its own, or several change
      together.
    enter: what chooses each environment's place in a room.
  """
  camera = env.scene[sensor_name]
  assert isinstance(camera, PhotorealCamera)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  enter(env, env_ids, sensor_name)
  numbers = _Numbers(camera.dice.roll(env_ids, 18))

  strength = numbers.stops(ranges.light_strength)
  turn = torch.deg2rad(numbers.evenly(ranges.light_turn, 2))
  camera.set_main_light(env_ids, strength, turn)

  model = camera.model
  model.automatic[env_ids] = float(ranges.automatic_exposure)
  model.exposure_bias[env_ids] = numbers.evenly(ranges.exposure_bias)
  model.white_balance[env_ids] = white_balance(numbers.evenly(ranges.white_balance))
  model.noise[env_ids, 0] = numbers.evenly(ranges.shot_noise)
  model.noise[env_ids, 1] = numbers.evenly(ranges.read_noise)
  model.blur[env_ids] = numbers.evenly(ranges.blur)
  model.exposure_time[env_ids] = numbers.evenly(ranges.exposure_time)
  model.tone[env_ids] = numbers.evenly(ranges.tone)

  k, fields = camera.camera_id, env.sim.model
  position, quat, fovy = (
    env.sim.get_default_field(name)[k] for name in ("cam_pos", "cam_quat", "cam_fovy")
  )
  fields.cam_pos[env_ids, k] = position + numbers.evenly(ranges.camera_shift, 3)
  angles = torch.deg2rad(numbers.evenly(ranges.camera_turn, 3))
  tilt = quat_from_euler_xyz(*angles.unbind(1))
  fields.cam_quat[env_ids, k] = quat_mul(quat.expand_as(tilt), tilt)
  fields.cam_fovy[env_ids, k] = fovy * numbers.evenly(ranges.zoom)

  looks = []
  for pattern, use in (materials or {}).items():
    changed = camera.find_materials(pattern)
    draw = camera.dice.roll(env_ids, 5 * len(changed)).view(len(env_ids), -1, 5)
    if use and ranges.materials:
      known = camera.materials.get(use)
      choice = camera.find_materials(use) if known is None else known
      like = choice[(draw[..., 0] * len(choice)).long()]
    else:
      like = changed.expand(len(env_ids), -1)
    tint = _between(draw[..., 1:2], ranges.colour if use else ranges.own_colour, True)
    if use and ranges.colour != UNCHANGED.colour:
      dyed = camera.dyed[like][..., None]
      tint = torch.where(dyed, tint * _any_colour(draw[..., 2:]), tint)
    looks.append((changed, like, tint.expand(-1, -1, 3)))
  if looks:
    # All at once: this runs at almost every step of a training.
    changed, like, tint = zip(*looks, strict=True)
    camera.set_materials(
      env_ids, torch.cat(changed), torch.cat(like, 1), torch.cat(tint, 1)
    )


def white_balance(kelvin: torch.Tensor) -> torch.Tensor:
  """(n, 3) what red, green and blue are multiplied with.

  A camera that takes warm light for white makes everything blue. Green stays as it is.
  """
  gains = black_body(torch.full_like(kelvin, 5000.0)) / black_body(kelvin)
  return gains / gains[:, 1:2]


def black_body(kelvin: torch.Tensor) -> torch.Tensor:
  """The colour of glowing light, (n, 3) linear sRGB. From 1,667 to 25,000 K.

  After Kim et al., "Design of advanced color temperature control system for HDTV
  applications", 2002.
  """
  t = 1000.0 / kelvin
  cool = -3.0258469 * t**3 + 2.1070379 * t**2 + 0.2226347 * t + 0.24039
  warm = -0.2661239 * t**3 - 0.2343589 * t**2 + 0.8776956 * t + 0.179910
  x = torch.where(kelvin > 4000, cool, warm)
  y_cool = 3.081758 * x**3 - 5.8733867 * x**2 + 3.75112997 * x - 0.37001483
  y_warm = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
  y = torch.where(kelvin > 4000, y_cool, y_warm)
  xyz = torch.stack([x / y, torch.ones_like(x), (1 - x - y) / y], -1)
  to_rgb = [
    [3.2406, -1.5372, -0.4986],
    [-0.9689, 1.8758, 0.0415],
    [0.0557, -0.2040, 1.0570],
  ]
  return xyz @ torch.tensor(to_rgb, device=kelvin.device, dtype=kelvin.dtype).T


def _between(draw: torch.Tensor, limits: Range, in_stops: bool = False) -> torch.Tensor:
  if in_stops and limits[0] != limits[1]:
    if limits[0] <= 0:
      raise ValueError(f"{limits} is drawn in stops, so it has to start above 0")
    return torch.exp(_between(draw, tuple(np.log(limits))))
  low, high = limits
  return float(low) + (float(high) - float(low)) * draw


def _any_colour(draw: torch.Tensor) -> torch.Tensor:
  """Paints: (..., 3) numbers to (..., 3) linear colours, often pale, sometimes strong."""
  hue, strong, bright = draw.unbind(-1)
  wheel = torch.tensor([0.0, 2 / 3, 1 / 3], device=draw.device)
  pure = (torch.abs((hue[..., None] + wheel) % 1 * 6 - 3) - 1).clamp(0, 1)
  return (1 - strong[..., None] * (1 - pure)) * (0.05 + 0.95 * bright[..., None])


class _Numbers:
  """Hands out random numbers, always the same one for the same purpose."""

  def __init__(self, drawn: torch.Tensor) -> None:
    self._drawn, self._used = drawn, 0

  def evenly(self, limits: Range, count: int = 0) -> torch.Tensor:
    return _between(self._next(count), limits)

  def stops(self, limits: Range) -> torch.Tensor:
    return _between(self._next(0), limits, in_stops=True)

  def _next(self, count: int) -> torch.Tensor:
    here = self._used
    self._used += max(count, 1)
    return self._drawn[:, here : self._used] if count else self._drawn[:, here]
