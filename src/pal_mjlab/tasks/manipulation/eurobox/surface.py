"""What a euro box looks like up close: worn blue plastic, and paper labels.

The textures of the plastic cover the crate's whole sheet (see `shape.Sheet`), so that edges
are rubbed pale, hollows are dark, and the floor has the marks of what was thrown on it.
"""

from functools import lru_cache

import numpy as np

from pal_mjlab.tasks.manipulation.eurobox.shape import (
  ENDS,
  FLOOR,
  HALF,
  LENGTH,
  MIDDLES,
  SIDE,
  WIDTH,
  Design,
  Sheet,
  outside,
  relief,
  ribs,
  sheet,
)

BLUES = (
  (0.006, 0.082, 0.36),  # as in Mecalux's catalogue
  (0.02, 0.06, 0.34),  # as on its conveyors
  (0.008, 0.13, 0.46),
)
"""Linear, the share of light that new plastic gives back."""
WEARS = (0.3, 0.65, 1.0)
"""From nearly new to years in a warehouse."""
_PALE = np.array([0.4, 0.46, 0.55])
"""What rubbed plastic turns towards."""
_DIRT = np.array([0.06, 0.055, 0.05])
_ROUGHNESS = 0.42
_BOUNCED = 0.2
"""The share of the missing light that comes back from the other walls of the crate."""
_WIDE, _HIGH = 2048, 1024
"""Texels, about 1 mm each."""


def plastic(height: float, design: Design, wear: float) -> dict[str, np.ndarray]:
  """The textures of one crate, uint8 (high, wide, 3).

  "colour_0" and so on, one for each of `BLUES`, are sRGB. "normal" and "orm" are linear; the
  second is the light from around that arrives, roughness and metalness.
  """
  parts, rng = sheet(height, design), np.random.default_rng(round(100 * wear))
  open_sky, steep, edge, proud, soft, patchy, fine = _crate_maps(height, design)
  hollow = 1 - open_sky
  scratches, scuffs = _marks(rng, parts, proud)

  rubbed = edge * np.clip(0.55 + 0.35 * patchy + 0.2 * fine, 0, 1)
  pale = np.clip(wear * (0.4 * rubbed + 0.5 * scratches + 0.22 * scuffs), 0, 0.6)
  dirt = np.clip(0.4 * soft + 0.5 * patchy - 0.2, 0, 1) * (0.4 + 0.6 * hollow)
  dirt = np.clip(0.3 * wear * dirt, 0, 0.5)
  shade = 1 + 0.03 * soft + 0.02 * wear * fine
  maps = {}
  for number, blue in enumerate(BLUES):
    colour = shade[..., None] * blue
    colour += pale[..., None] * (_PALE - colour)
    colour += dirt[..., None] * (_DIRT - colour)
    maps[f"colour_{number}"] = _bytes(_encoded(colour))

  roughness = _ROUGHNESS + 0.02 * fine + 0.03 * soft
  roughness += wear * (0.12 * scuffs + 0.15 * scratches + 0.1 * dirt + 0.05)
  # The sides of the ribs face each other, but the renderer has them reflect the windows of
  # the room. From afar that is a row of bright dots, so what cannot see the room is dull.
  roughness += np.maximum(steep, 0.6 * hollow) * (1 - roughness)
  maps["orm"] = _bytes(np.stack([open_sky, roughness, np.zeros_like(shade)], -1))

  # Heights in metres: grain, scratches, and the slight waves of a panel that has cooled.
  bumps = 6e-6 * fine - 2e-5 * wear * scratches + 2.5e-4 * soft
  down, right = np.gradient(bumps)
  metre = _WIDE / parts.size[0], _HIGH / parts.size[1]
  slope = np.stack([-right * metre[0], down * metre[1], np.ones_like(bumps)], -1)
  normal = slope / np.linalg.norm(slope, axis=-1, keepdims=True)
  maps["normal"] = _bytes(0.5 + 0.5 * normal)
  return maps


def label(number: int) -> np.ndarray:
  """A printed label with a bar code and lines that only look like text, uint8 sRGB."""
  rng = np.random.default_rng(number)
  high, wide = 128, 224
  paper = np.array([(0.8, 0.8, 0.78), (0.74, 0.7, 0.6), (0.78, 0.8, 0.8)][number % 3])
  ink = np.zeros((high, wide))
  code = slice(18, 74) if number % 2 else slice(50, 108)
  bars = np.repeat(rng.random(92) < 0.5, 2)
  ink[code, 20 : 20 + len(bars)] = bars
  for row in range(12, high - 12, 11):
    if row + 7 < code.start - 2 or row > code.stop + 4:
      at = 20
      while at < wide - 40 and rng.random() < 0.88:
        word = int(rng.integers(8, 34))
        ink[row : row + 6, at : at + word] = rng.random((6, word)) < 0.6
        at += word + 6
  stained = 1 - 0.12 * np.clip(_smooth(rng.normal(size=ink.shape), 12), 0, 1)
  return _bytes(_encoded((stained * (1 - 0.93 * ink))[..., None] * paper))


@lru_cache(maxsize=4)
def _crate_maps(height: float, design: Design) -> tuple[np.ndarray, ...]:
  """What all crates of a kind share, per texel.

  From 0 to 1, the share of the light from around that arrives, whether it is the side of a
  rib, how close it is to an edge, and how much it is rubbed against; and three sizes of noise.
  """
  parts, rng = sheet(height, design), np.random.default_rng(0)
  across = (np.arange(_WIDE) + 0.5) / _WIDE * parts.size[0]
  up = (np.arange(_HIGH) + 0.5)[:, None] / _HIGH * parts.size[1]
  metre = np.array([_HIGH / parts.size[1], _WIDE / parts.size[0]])
  open_sky, steep, edge, proud = np.ones((_HIGH, _WIDE)), *np.zeros((3, _HIGH, _WIDE))

  shape = outside(height, design)
  rows = up[:, 0] < shape.flat_up[-1]
  out = relief(
    ribs(height, design),
    np.interp(across, shape.flat_around, shape.around),
    np.interp(up[rows], shape.flat_up, shape.up),
  )
  for reach, much in ((0.003, 0.4), (0.01, 0.6)):
    lower = np.clip(_smooth(out, reach * metre) - out, 0, None) / SIDE
    open_sky[rows] *= 1 - much * lower / (lower + 0.15)
  slope = np.hypot(*(np.gradient(out, axis=i) * metre[i] for i in (0, 1)))
  steep[rows] = np.clip(2 * _smooth((slope > 0.2) * 1.0, 1), 0, 1)
  edge[rows] = np.clip((out - _smooth(out, 0.0015 * metre)) / 0.002, 0, 1)
  proud[rows] = (out / SIDE) ** 2

  rows = (up[:, 0] > parts.inside[1]) & (up[:, 0] < parts.rim[1])
  deep = height - np.clip(up[rows] - parts.inside[1], FLOOR, height - 1e-3)
  side = np.minimum(np.searchsorted(ENDS, across), 3)
  along, facing = HALF[(side + 1) % 4], 2 * HALF[side]
  aside = np.clip(across - MIDDLES[side], -along, along)
  open_sky[rows] = _open_above_wall(deep, facing, along - aside, along + aside)
  proud[rows] = 0.4 * (deep / height).clip(0, 1)

  rows = up[:, 0] > parts.floor[1]
  x, y = across - LENGTH / 2, up[rows] - parts.floor[1] - WIDTH / 2
  x, y = np.clip(x, -HALF[0], HALF[0]), np.clip(y, -HALF[1], HALF[1])
  floor = across < parts.underside[0]
  sky = _open_above_floor(
    height - FLOOR, HALF[0] + x, HALF[0] - x, HALF[1] + y, HALF[1] - y
  )
  # The underside has a lattice of thin ribs (c), here only painted.
  x = across - parts.underside[0] - LENGTH / 2
  y = up[rows] - parts.floor[1] - WIDTH / 2
  lattice = [np.abs((x + way * y) / 0.028 % 1 - 0.5) < 0.05 for way in (-1, 1)]
  pocket = (across < parts.handles[0]) & ~lattice[0] & ~lattice[1]
  open_sky[rows] = np.where(floor, sky, np.where(pocket, 0.35, 1))
  proud[rows] = 0.8

  rows = (up[:, 0] > parts.rim[1]) & (up[:, 0] < parts.rim[1] + 0.02)
  edge[rows], proud[rows] = 0.45, 1
  noises = (_noise(rng, metres, parts) for metres in (0.13, 0.03, 0.003))
  return open_sky, steep, edge, proud, *noises


def _open_above_wall(deep, facing, left, right) -> np.ndarray:
  """The share of the light that reaches a point on a wall, `deep` under the rim.

  Light comes from everywhere over the crate, between a wall `facing` metres away and two
  others on the `left` and the `right`. What misses the opening is bounced around.
  """
  slant = np.hypot(deep, facing)
  sky = np.zeros(np.broadcast(deep, facing).shape)
  for aside in (left, right):
    sky += np.arctan(aside / deep) - deep / slant * np.arctan(aside / slant)
  sky /= 2 * np.pi
  # At the rim half of what a wall faces is sky, and the other half the crate itself.
  return _BOUNCED + (1 - _BOUNCED) * sky


def _open_above_floor(deep: float, *walls: np.ndarray) -> np.ndarray:
  """The same for a point on the floor, by its distances to the walls: -x, +x, -y, +y."""
  sky = 0
  for x in walls[:2]:
    for y in walls[2:]:
      a, b = np.hypot(deep, x), np.hypot(deep, y)
      sky = sky + x / a * np.arctan(y / a) + y / b * np.arctan(x / b)
  return _BOUNCED + (1 - _BOUNCED) * sky / (2 * np.pi)


def _marks(
  rng: np.random.Generator, parts: Sheet, proud: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Thin scratches and broad scuffs, 0 to 1, most of them where the crate stands out."""
  texel = np.array(parts.size) / (_WIDE, _HIGH)
  scratches, scuffs = np.zeros((2, _HIGH, _WIDE))
  floor = parts.floor[1]
  for number in range(1400):
    broad = number % 5 == 0
    start = rng.random(2) * parts.size
    # Around the crate they run level, as on a conveyor, and on the floor any way.
    angle = rng.normal(0, 0.12) if start[1] < floor else rng.uniform(0, np.pi)
    length = rng.exponential(0.05 if broad else 0.03) + 0.004
    steps = np.linspace(0, 1, int(length / texel.min()) + 2)
    bent = angle + rng.normal(0, 0.15) * steps
    way = np.stack([np.cos(bent), np.sin(bent)], 1) * (steps[:, None] * length)
    x, y = ((start + way) / texel).astype(int).T
    strength = rng.uniform(0.2, 1) * np.sin(np.pi * (0.05 + 0.9 * steps))
    x, inside = x % _WIDE, (y >= 0) & (y < _HIGH)
    if broad:
      for off in range(int(rng.integers(2, 7))):
        rows = np.clip(y + off, 0, _HIGH - 1)
        streak = strength * rng.uniform(0.3, 1)
        np.maximum.at(scuffs, (rows[inside], x[inside]), streak[inside])
    else:
      np.maximum.at(scratches, (y[inside], x[inside]), strength[inside])
  amount = 0.25 + 0.75 * proud
  return _smooth(scratches, 0.5) * amount, _smooth(scuffs, 1.2) * amount


def _noise(rng: np.random.Generator, metres: float, parts: Sheet) -> np.ndarray:
  """Spots of about this size, with mean 0 and standard deviation 1."""
  texels = 0.4 * metres * np.array([_HIGH / parts.size[1], _WIDE / parts.size[0]])
  spots = _smooth(rng.normal(size=(_HIGH, _WIDE)), texels)
  return (spots - spots.mean()) / spots.std()


def _smooth(image: np.ndarray, texels: float | np.ndarray) -> np.ndarray:
  """A Gaussian blur with this standard deviation, down and across."""
  down, across = np.broadcast_to(texels, 2)
  waves = (
    np.fft.fftfreq(image.shape[0])[:, None] * down,
    np.fft.rfftfreq(image.shape[1]) * across,
  )
  keep = np.exp(-2 * np.pi**2 * (waves[0] ** 2 + waves[1] ** 2))
  return np.fft.irfft2(np.fft.rfft2(image) * keep, image.shape)


def _encoded(linear: np.ndarray) -> np.ndarray:
  """sRGB."""
  linear = np.clip(linear, 0, 1)
  bright = 1.055 * np.maximum(linear, 1e-6) ** (1 / 2.4) - 0.055
  return np.where(linear <= 0.0031308, 12.92 * linear, bright)


def _bytes(image: np.ndarray) -> np.ndarray:
  return np.uint8(np.round(255 * np.clip(image, 0, 1)))
