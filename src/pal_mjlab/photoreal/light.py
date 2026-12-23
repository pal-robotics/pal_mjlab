"""The light in a room: how bright its lamps and windows are, and which one is the main one."""

from dataclasses import dataclass

import numpy as np
import warp as wp
from scipy import ndimage

PEAK = 12.0
"""How many times brighter than white paper lamps and windows are taken to be."""
LOWEST_LIGHT = -0.17
"""Sine of 10 degrees below the horizon. White things further down are tables and floors,
unless they are the lower end of a window."""
_NEAR_WHITE = 0.85
_BRIGHT = 3.0
"""The main light is this many times brighter than the mean of its room."""
_LEAST_SHARE = 0.15
"""And gives at least this much of the light on a surface that faces it."""
_LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


@dataclass(frozen=True)
class MainLight:
  direction: np.ndarray
  """Unit vector from the room's middle towards the light, in the room's axes."""
  colour: np.ndarray
  """Linear light (irradiance) that arrives at a surface facing it."""
  angle: float
  """Diameter, degrees."""


def restore_highlights(
  linear: np.ndarray, white: float, peak: float = PEAK
) -> np.ndarray:
  """Make what is as bright as the scan can store as bright as lamps and windows are.

  Args:
    linear: (..., 3), linear light.
    white: the brightest value of this scan.
    peak: how many times brighter it becomes.
  """
  x = np.clip((linear.min(-1, keepdims=True) / white - _NEAR_WHITE) / 0.15, 0, 1)
  return linear * (1 + (peak - 1) * x * x * (3 - 2 * x))


@wp.func
def whiteness(linear: wp.vec3, white: wp.float32) -> wp.float32:
  """For kernels: `restore_highlights` multiplies with 1 + (peak - 1) * this."""
  x = wp.clamp((wp.min(linear) / white - 0.85) / 0.15, 0.0, 1.0)
  return x * x * (3.0 - 2.0 * x)


def is_near_white(linear: np.ndarray, white: float) -> np.ndarray:
  """Where `restore_highlights` would change something."""
  return linear.min(-1) / white > _NEAR_WHITE


def glowing(bright: np.ndarray) -> np.ndarray:
  """Which bright parts of a light map are lamps and windows, (h, 2h) bool.

  Whole areas, so that no window is cut in two: those that are mostly above `LOWEST_LIGHT`.
  """
  unit, area = map_directions(len(bright))
  areas = _connected(bright)
  numbers = range(areas.max() + 1)
  above = ndimage.sum(area * (unit[..., 2] > LOWEST_LIGHT), areas, numbers)
  mostly = above > 0.5 * ndimage.sum(area, areas, numbers)
  return bright & mostly[areas]


def map_directions(height: int) -> tuple[np.ndarray, np.ndarray]:
  """Unit vectors through the pixels of a light map, and the solid angle of each.

  The top row looks up, the centre column along +x, and +y is to its left.
  """
  down = (np.arange(height) + 0.5) / height * np.pi
  left = np.pi - (np.arange(2 * height) + 0.5) / height * np.pi
  down, left = np.meshgrid(down, left, indexing="ij")
  across = np.sin(down)
  unit = np.stack([across * np.cos(left), across * np.sin(left), np.cos(down)], -1)
  return unit, across * (np.pi / height) ** 2


def split_light(light_map: np.ndarray) -> tuple[np.ndarray, MainLight | None]:
  """Take the main light out of a light map, (h, 2h, 3) linear.

  Returns the map without it and the light, or the map itself where nothing stands out.
  """
  unit, area = map_directions(len(light_map))
  power = light_map @ _LUMINANCE * area
  bright = light_map @ _LUMINANCE > _BRIGHT * power.sum() / area.sum()
  areas = _connected(glowing(bright))
  if areas.max() == 0:
    return light_map, None
  main = areas == 1 + np.argmax(ndimage.sum(power, areas, range(1, areas.max() + 1)))

  direction = (unit * np.where(main, power, 0)[..., None]).sum((0, 1))
  direction /= np.linalg.norm(direction)
  ring = _grow(main, 3) & ~_grow(main, 1)
  rest = light_map.copy()
  rest[main] = np.median(light_map[ring], axis=0)
  facing = np.maximum(unit @ direction, 0) * area
  colour = np.einsum("rcx,rc->x", light_map - rest, facing)
  whole = np.einsum("rcx,rc->x", light_map, facing)
  if colour @ _LUMINANCE < _LEAST_SHARE * (whole @ _LUMINANCE):
    return light_map, None
  angle = 2 * np.arccos(1 - area[main].sum() / (2 * np.pi))
  return rest, MainLight(direction, colour, float(np.degrees(angle)))


def _connected(mask: np.ndarray) -> np.ndarray:
  """Number the connected areas from 1. The left and right borders touch."""
  areas, _ = ndimage.label(mask, np.ones((3, 3)))
  for row in np.flatnonzero(mask[:, 0] & mask[:, -1]):
    areas[areas == areas[row, -1]] = areas[row, 0]
  # Joining leaves gaps in the numbers. 0 is what is not in the mask.
  return np.unique(areas, return_inverse=True)[1].reshape(mask.shape)


def _grow(mask: np.ndarray, pixels: int) -> np.ndarray:
  wide = np.pad(mask, ((0, 0), (pixels, pixels)), mode="wrap")
  grown = ndimage.binary_dilation(wide, np.ones((3, 3)), iterations=pixels)
  return grown[:, pixels:-pixels]
