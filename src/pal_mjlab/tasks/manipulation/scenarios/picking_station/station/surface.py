"""What the station is made of: one table of materials, and the textures that they wear.

Colours are linear, the share of light that a surface gives back. They were judged
against the photos, whose light and colours were edited, so take them as right to about
a fifth.

Everything is painted here, except the wood, which starts from ambientCG's WoodFloor051
(CC0).
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, zoom

WOOD = Path(__file__).resolve().parent.parent / "assets/wood"


class Look(NamedTuple):
  colour: tuple[float, float, float]
  roughness: float
  metallic: float = 0.0
  texture: str | None = None
  """One of `textures`. Its colour, if it has any, takes the place of `colour`."""
  metres: float = 1.0
  """How wide one repeat of the texture is. 0: it covers the part once."""
  emission: float = 0.0


LOOKS = {
  "wood": Look((0.61, 0.375, 0.20), 0.36, texture="wood", metres=1.32),
  "joint": Look((0.43, 0.26, 0.13), 0.6),
  "grey": Look((0.52, 0.51, 0.51), 0.45, texture="paint", metres=0.25),
  "trim_edge": Look((0.60, 0.58, 0.56), 0.45, texture="paint", metres=0.25),
  "trim": Look((0.60, 0.58, 0.56), 0.45, texture="trim", metres=0.0),
  "blue": Look((0.002, 0.040, 0.138), 0.17, texture="paint", metres=0.25),
  "platform_blue": Look((0.001, 0.046, 0.148), 0.26, texture="paint", metres=0.25),
  "rail_blue": Look((0.006, 0.024, 0.115), 0.20, texture="coarse_paint", metres=0.12),
  "logo": Look((0.002, 0.085, 0.33), 0.5),
  "dark": Look((0.008, 0.008, 0.009), 0.8),
  "interior": Look((0.10, 0.11, 0.12), 0.7),
  "black": Look((0.014, 0.014, 0.015), 0.55),
  "post": Look((0.012, 0.016, 0.03), 0.4),
  "pad": Look((0.075, 0.076, 0.080), 0.7, texture="leather", metres=0.12),
  "foam": Look((0.064, 0.065, 0.071), 0.90, texture="foam", metres=1.6),
  "foam_worn": Look((0.064, 0.065, 0.071), 0.90, texture="foam_worn", metres=0.0),
  "aluminium": Look((0.60, 0.56, 0.53), 0.5),
  "aluminium_dark": Look((0.22, 0.22, 0.24), 0.45),
  "steel": Look((0.55, 0.54, 0.52), 0.3, metallic=1.0),
  "brass": Look((0.60, 0.42, 0.18), 0.35, metallic=1.0),
  "roller": Look((0.36, 0.34, 0.31), 0.4),
  "ramp": Look((0.045, 0.045, 0.045), 0.5, texture="ramp", metres=0.0),
  "belt": Look((0.58, 0.085, 0.012), 0.45),
  "yellow": Look((0.78, 0.56, 0.01), 0.45),
  "red": Look((0.62, 0.018, 0.012), 0.35),
  "red_dark": Look((0.30, 0.03, 0.015), 0.4),
  "white": Look((0.7, 0.7, 0.7), 0.5),
  "button_blue": Look((0.01, 0.07, 0.25), 0.3),
  "glass": Look((0.06, 0.12, 0.20), 0.08, texture="window", metres=0.0),
  "screen_housing": Look((0.020, 0.019, 0.019), 0.45),
  "screen": Look((0.02, 0.02, 0.02), 0.25, texture="screen", metres=0.0, emission=0.85),
  "ring": Look((0.62, 1.0, 0.42), 0.5, emission=1.15),
  "ring_face": Look(
    (0.4, 0.5, 0.3), 0.5, texture="ring_face", metres=0.0, emission=0.55
  ),
  "two_buttons": Look((0.12, 0.11, 0.11), 0.4, texture="two_buttons", metres=0.0),
  "led": Look((0.90, 0.93, 1.0), 0.5, emission=2.2),
  "lamp_blue": Look((0.25, 0.45, 1.0), 0.4, emission=1.4),
  "lamp_green": Look((0.15, 0.95, 0.55), 0.4, emission=0.9),
}
"""Emission is a share of white, as raywarp takes it. It lights nothing around it."""
UNLIT = {
  "ring": Look((0.50, 0.54, 0.47), 0.4),
  "ring_face": Look((0.4, 0.5, 0.3), 0.5, texture="ring_face_off", metres=0.0),
  "trim": LOOKS["trim_edge"],
}
"""The same where a light is off."""


def encoded(linear) -> np.ndarray:
  """Linear light as sRGB, 0 to 1."""
  x = np.clip(linear, 0, 1)
  return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def decoded(srgb) -> np.ndarray:
  x = np.asarray(srgb, float)
  return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _bytes(x) -> np.ndarray:
  return np.uint8(np.clip(x, 0, 1) * 255 + 0.5)


def _noise(rng, shape, size, wrap=True) -> np.ndarray:
  """Soft noise with a spread of 1, in blots of `size` texels, that repeats without a
  seam."""
  size = np.broadcast_to(size, 2)
  step = np.maximum(1, (size / 3).astype(int))
  small = rng.normal(size=[max(4, s // k) for s, k in zip(shape, step, strict=True)])
  small = gaussian_filter(small, size / step, mode="wrap" if wrap else "reflect")
  big = zoom(
    np.pad(small, 2, mode="wrap"),
    [s / n for s, n in zip(shape, small.shape, strict=True)],
    order=1,
  )
  cut = [int(2 * s / n) for s, n in zip(shape, small.shape, strict=True)]
  big = big[cut[0] : cut[0] + shape[0], cut[1] : cut[1] + shape[1]]
  return (big - big.mean()) / big.std()


def _normal_map(height: np.ndarray, texel: float) -> np.ndarray:
  """From heights in metres. Its rows count downwards."""
  down = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2 / texel
  right = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2 / texel
  n = np.stack([-right, down, np.ones_like(height)], -1)
  return _bytes(0.5 + 0.5 * n / np.linalg.norm(n, axis=-1, keepdims=True))


def _grey(x) -> np.ndarray:
  return _bytes(x)[..., None].repeat(3, -1)


def wood(size: int) -> dict[str, np.ndarray]:
  """Beech staves, 55 mm wide: paler, warmer and calmer than the oak they are made
  from."""
  colour = decoded(
    np.asarray(Image.open(WOOD / "colour.jpg").convert("RGB"), float) / 255
  )
  rough = np.asarray(Image.open(WOOD / "roughness.jpg").convert("L"), float) / 255
  light = colour.mean(-1)
  soft = gaussian_filter(light, (1.0, 5.0), mode="wrap")  # along the grain
  staves = gaussian_filter(light, (2.0, 60.0), mode="wrap")
  value = 0.62 * (staves / staves.mean() - 1) + 0.22 * ((soft - staves) / soft.mean())
  value = 1 + 0.85 * value
  look = np.array(LOOKS["wood"].colour)
  # Darker wood is also redder.
  out = look * value[..., None] ** np.array([0.75, 1.05, 1.45])
  rng = np.random.default_rng(3)
  worn = _noise(rng, light.shape, 160)
  # Small knots and smudges, a few on every metre, longer along the grain.
  marks = _noise(rng, light.shape, (7, 26)) + 0.6 * _noise(rng, light.shape, (18, 60))
  marks = np.clip(marks - 2.6, 0, 1.2) / 1.2
  out *= (1 + 0.03 * worn)[..., None]
  out *= 1 - marks[..., None] * np.array([0.35, 0.50, 0.62])
  roughness = LOOKS["wood"].roughness + 0.25 * (rough - rough.mean()) + 0.03 * worn
  height = 2.5e-5 * (soft - staves) / light.std()
  maps = {
    "colour": _bytes(encoded(out)),
    "roughness": _grey(roughness),
    "normal": _normal_map(height, LOOKS["wood"].metres / len(light)),
  }
  return {k: _shrunk(v, size) for k, v in maps.items()}


def paint(size: int, coarse: bool = False) -> dict[str, np.ndarray]:
  """The skin of powder coating, like that of an orange."""
  rng = np.random.default_rng(1)
  metres = 0.12 if coarse else 0.25
  texel = metres / size
  bumps = _noise(rng, (size, size), 0.0012 / texel) + 0.5 * _noise(
    rng, (size, size), 0.003 / texel
  )
  height = (2.2e-5 if coarse else 7e-6) * bumps
  return {"normal": _normal_map(height, texel)}


def leather(size: int) -> dict[str, np.ndarray]:
  """The knee pads' fabric."""
  rng = np.random.default_rng(2)
  texel = LOOKS["pad"].metres / size
  t = np.arange(size) / size * 2 * np.pi
  weave = np.sin(60 * t)[:, None] * np.sin(60 * t)[None]
  height = 2.5e-5 * weave + 2e-5 * _noise(rng, (size, size), 0.0015 / texel)
  shade = 1 + 0.10 * weave + 0.06 * _noise(rng, (size, size), 6)
  colour = np.array(LOOKS["pad"].colour) * shade[..., None]
  return {"colour": _bytes(encoded(colour)), "normal": _normal_map(height, texel)}


def foam(size: int) -> dict[str, np.ndarray]:
  """A dark, matt foam mat: fine grain, dust, and a few pale scuffs."""
  rng = np.random.default_rng(4)
  shape = (size, size)
  dust = _noise(rng, shape, size / 14) + 0.7 * _noise(rng, shape, size / 40)
  scuffs = Image.new("L", (size, size), 0)
  draw = ImageDraw.Draw(scuffs)
  for _ in range(40):
    x, y = rng.uniform(0, size, 2)
    long, wide = rng.uniform(0.02, 0.09) * size, rng.uniform(0.002, 0.008) * size
    start, turn = rng.uniform(0, 300), rng.uniform(20, 70)
    pale = int(rng.uniform(50, 150))
    for dx in (-size, 0, size):
      for dy in (-size, 0, size):
        box = [x + dx - long, y + dy - long * 0.6, x + dx + long, y + dy + long * 0.6]
        draw.arc(box, start, start + turn, fill=pale, width=max(1, int(wide)))
  scuffs = gaussian_filter(np.asarray(scuffs, float) / 255, size / 700, mode="wrap")
  scuffs *= np.clip(0.5 + 0.5 * _noise(rng, shape, size / 120), 0, 1.5)
  return _foam_maps(rng, 0.02 * dust + 0.3 * scuffs, np.zeros(shape))


def foam_worn(size: int, metres=(3.03, 1.04)) -> dict[str, np.ndarray]:
  """The mat that the operator stands on, +y to the right and into the station upwards.

  Faint prints of shoes lie on it, most of them close to the counter and before the
  crates, where it is also a little paler from use.
  """
  wide, high = size, round(size * metres[1] / metres[0])
  texel = metres[0] / wide
  shape, rng = (high, wide), np.random.default_rng(11)
  dust = _noise(rng, shape, 0.11 / texel, wrap=False)
  dust += 0.7 * _noise(rng, shape, 0.04 / texel, wrap=False)
  prints = np.zeros(shape)
  for _ in range(46):
    middle = np.array([rng.normal(0.0, 0.62), rng.normal(0.70, 0.16)])  # y, and up
    turn = np.radians(rng.normal(0, 22) + 90 * (rng.random() < 0.15))
    left = rng.random() < 0.5
    prints += rng.uniform(0.15, 1.0) * _shoe(shape, texel, middle, turn, left)
  across, up = np.meshgrid(
    (np.arange(wide) + 0.5) * texel - metres[0] / 2,
    (np.arange(high)[::-1] + 0.5) * texel,
  )
  used = np.exp(-0.5 * (across / 0.85) ** 2 - 0.5 * ((up - 0.68) / 0.22) ** 2)
  patchy = np.clip(0.6 + 0.4 * _noise(rng, shape, 0.02 / texel, wrap=False), 0, 1.5)
  prints = gaussian_filter(np.clip(prints, 0, 1.6) * patchy, 0.0022 / texel)
  return _foam_maps(rng, 0.018 * dust + 0.045 * used + 0.085 * prints, prints)


def _foam_maps(rng, pale: np.ndarray, pressed: np.ndarray) -> dict[str, np.ndarray]:
  look = LOOKS["foam"]
  fine = rng.normal(size=pale.shape)
  pale = np.clip(0.08 + pale, 0, 0.6)[..., None]
  colour = np.array(look.colour) * (1 + 0.07 * fine)[..., None]
  colour += pale * (np.array([0.195, 0.197, 0.21]) - colour)
  roughness = look.roughness - 0.05 * pressed + 0.015 * fine
  return {"colour": _bytes(encoded(colour)), "roughness": _grey(roughness)}


def _shoe(shape, texel: float, middle, turn: float, left: bool) -> np.ndarray:
  """The print of a working shoe, 0 to 1: its outline, and bars across it."""
  high, wide = shape
  across = (np.arange(wide) + 0.5) * texel - wide * texel / 2 - middle[0]
  up = ((np.arange(high)[::-1] + 0.5) * texel - middle[1])[:, None]
  a = np.cos(turn) * up - np.sin(turn) * across  # along the shoe, the toe ahead
  b = np.sin(turn) * up + np.cos(turn) * across
  b = b if left else -b
  ball = ((a - 0.055) / 0.090) ** 2 + ((b + 0.004) / 0.050) ** 2
  heel = ((a + 0.100) / 0.046) ** 2 + (b / 0.037) ** 2
  waist = np.maximum(np.abs(a + 0.035) / 0.055, np.abs(b - 0.006) / 0.026) ** 4
  inside = np.clip(4 * (1 - np.minimum(np.minimum(ball, heel), 1.5 * waist)), 0, 1)
  bars = 0.55 + 0.45 * np.tanh(3 * np.sin(2 * np.pi * (a + 0.12 * np.abs(b)) / 0.017))
  return inside * bars


def ramp(size: int, metres=(1.21, 0.52)) -> dict[str, np.ndarray]:
  """The dark sheet between the belts, y across and up the ramp, seen from the operator.

  It has the screws beside the belts, what crates have rubbed, and the brass of the
  rollers.
  """
  wide, high = size, round(size * metres[1] / metres[0])
  rng = np.random.default_rng(5)
  shape = (high, wide)
  soft = _noise(rng, shape, (high / 5, wide / 12), wrap=False)
  look = np.array(LOOKS["ramp"].colour)
  colour = (
    np.ones((*shape, 3))
    * look
    * (1 + 0.12 * soft + 0.05 * rng.normal(size=shape))[..., None]
  )
  streaks = _noise(rng, shape, (high / 2, 6), wrap=False) * np.clip(
    _noise(rng, shape, (high / 3, wide / 8), wrap=False), 0, 2
  )
  across = np.abs(np.linspace(-metres[0] / 2, metres[0] / 2, wide))
  lanes = np.clip((across - 0.12) / 0.05, 0, 1) * np.clip((0.58 - across) / 0.05, 0, 1)
  rubbed = np.clip(0.10 + 0.10 * streaks + 0.05 * soft, 0, 0.5) * lanes[None]
  colour += rubbed[..., None] * (np.array([0.20, 0.205, 0.20]) - colour)
  colour *= np.where(lanes[None] > 0.5, 1.0, 0.75)[..., None]
  image = Image.fromarray(_bytes(encoded(colour)))
  draw = ImageDraw.Draw(image)
  scale = wide / metres[0]

  def dot(y, up, radius, fill):
    x, v = wide / 2 - y * scale, high - up * scale
    draw.ellipse(
      [x - radius * scale, v - radius * scale, x + radius * scale, v + radius * scale],
      fill=fill,
    )

  for side in (1, -1):
    for belt in (0.605, 0.093):
      for up in (0.06, 0.24, 0.43):
        for off in (-0.018, 0.043):
          y = side * (belt - off)
          if abs(y) < metres[0] / 2:
            dot(y, up, 0.0042, (205, 200, 190))
  roughness = LOOKS["ramp"].roughness - 0.15 * rubbed + 0.05 * soft
  return {"colour": np.asarray(image), "roughness": _grey(roughness)}


def trim(size: int, metres=(3.0, 0.069)) -> dict[str, np.ndarray]:
  """The front of the light trim over the rail, with the green light that the rings
  throw on it."""
  wide, high = size, max(16, size // 32)
  along = (np.arange(wide) + 0.5) / wide * metres[0] - metres[0] / 2
  up = ((np.arange(high) + 0.5) / high)[::-1, None] * metres[1]
  colour = np.ones((high, wide, 3)) * np.array(LOOKS["trim"].colour)
  glow = np.zeros((high, wide))
  for k in range(6):
    middle = (k - 2.5) * 0.497
    glow += np.exp(
      -0.5 * ((along[None] - middle) / (0.045 + 0.35 * up)) ** 2 - up / 0.040
    )
  colour *= 1 - 0.10 * np.exp(-up / 0.012)[..., None]
  colour += glow[..., None] * np.array([-0.18, 0.36, -0.42])
  return {"colour": _bytes(encoded(np.clip(colour, 0.03, 1)))}


def ring_face(size: int, lit: bool = True) -> dict[str, np.ndarray]:
  """The middle of a light: two half moons with arrows, and a red digit between them."""
  k = 4
  n = size * k
  image = Image.new("RGB", (n, n), (205, 235, 185))
  draw = ImageDraw.Draw(image)

  def s(*p):
    return [v * n for v in p]

  moon, line = (120, 165, 90), (30, 45, 22)
  draw.pieslice(
    s(0.12, 0.10, 0.88, 0.86), 180, 360, fill=moon, outline=line, width=n // 36
  )
  draw.pieslice(
    s(0.12, 0.14, 0.88, 0.90), 0, 180, fill=moon, outline=line, width=n // 36
  )
  draw.rectangle(s(0.08, 0.36, 0.92, 0.64), fill=(190, 215, 165))
  red = np.zeros((n, n))
  red[int(0.40 * n) : int(0.60 * n), int(0.48 * n) : int(0.70 * n)] = 1
  red = gaussian_filter(red, n / 28)[..., None]
  image = Image.fromarray(
    np.uint8(np.asarray(image) * (1 - red) + red * np.array([235, 110, 85]))
  )
  draw = ImageDraw.Draw(image)
  for up, y in ((-1, 0.27), (1, 0.73)):
    for off in (0, 0.07):
      yy = y + up * (off - 0.03)
      draw.line(
        s(0.38, yy - up * 0.04, 0.5, yy + up * 0.03, 0.62, yy - up * 0.04),
        fill=line,
        width=n // 32,
      )
  image = np.asarray(image.resize((size, size), Image.LANCZOS))
  if not lit:  # grey plastic, and no digit
    grey = image.mean(-1, keepdims=True)
    image = np.uint8(0.62 * (0.85 * grey + 0.15 * image))
  return {"colour": image}


def two_buttons(size: int) -> dict[str, np.ndarray]:
  k = 4
  n = size * k
  image = Image.new("RGB", (n, n), (118, 110, 108))
  draw = ImageDraw.Draw(image)
  draw.ellipse(
    [0.16 * n, 0.16 * n, 0.84 * n, 0.84 * n],
    fill=(82, 74, 74),
    outline=(60, 54, 54),
    width=n // 50,
  )
  draw.ellipse([0.22 * n, 0.22 * n, 0.78 * n, 0.78 * n], fill=(92, 84, 84))
  draw.rounded_rectangle(
    [0.465 * n, 0.32 * n, 0.535 * n, 0.68 * n], n // 40, fill=(240, 238, 235)
  )
  return {"colour": np.asarray(image.resize((size, size), Image.LANCZOS))}


def window(size: int) -> dict[str, np.ndarray]:
  """What one sees through the acrylic, for the simulation, which draws nothing
  see-through.

  Blue crates, the light bar before them, and a reflection of the bright hall.
  """
  wide, high = size, size * 3 // 8
  up = np.linspace(1, 0, high)[:, None]
  along = np.linspace(0, 1, wide)[None]
  blue = np.array([0.012, 0.10, 0.36])
  colour = np.ones((high, wide, 3)) * blue
  colour *= (0.55 + 0.5 * up)[..., None]
  gap = np.clip((along - 0.86) / 0.02, 0, 1)
  colour = colour * (1 - gap[..., None]) + gap[..., None] * np.array(
    [0.02, 0.025, 0.03]
  )
  bar = np.clip(np.minimum(up - (-0.02), 0.20 - up) / 0.02, 0, 1) * np.ones_like(along)
  colour = colour * (1 - bar[..., None]) + bar[..., None] * np.array([0.30, 0.31, 0.32])
  rim = np.exp(-(((up - 0.93) / 0.012) ** 2)) * (along < 0.86)
  colour += rim[..., None] * np.array([0.04, 0.12, 0.25])
  colour += 0.05 * np.clip(up - 0.35 + 0.5 * along, 0, 1)[..., None]
  return {"colour": _bytes(encoded(colour))}


def screen(size: int) -> dict[str, np.ndarray]:
  """A page of settings as the warehouse program shows it, written anew."""
  k = 2
  w, h = size * k, size * k * 393 // 698
  image = Image.new("RGB", (w, h), (226, 234, 250))
  draw = ImageDraw.Draw(image)
  fonts = "/usr/share/fonts/truetype/dejavu/DejaVuSans"

  def font(share, bold=False):
    return ImageFont.truetype(
      f"{fonts}{'-Bold' if bold else ''}.ttf", max(8, int(share * h))
    )

  ink, side = (52, 66, 96), 0.165 * w
  draw.rectangle([0, 0, side, h], fill=(200, 214, 244))
  draw.rectangle([0, 0, side, 0.185 * h], fill=(32, 84, 190))
  for number, name in enumerate(
    ("Idioma", "Modo de trabajo", "Red", "Copiar", "Pantalla")
  ):
    y = (0.075 + 0.195 * number) * h
    r = 0.042 * h
    draw.ellipse([side / 2 - r, y - r, side / 2 + r, y + r], fill=(240, 245, 255))
    q = r * 0.45
    draw.rounded_rectangle(
      [side / 2 - q, y - q, side / 2 + q, y + q],
      q / 3,
      outline=(40, 90, 185),
      width=max(2, int(h / 300)),
    )
    draw.text(
      (side / 2, y + 0.068 * h),
      name,
      fill=(245, 248, 255) if number == 0 else ink,
      font=font(0.024),
      anchor="mm",
    )
  draw.text(
    (0.205 * w, 0.085 * h), "Idioma", fill=ink, font=font(0.033, True), anchor="lm"
  )
  names = (
    "English",
    "Deutsch",
    "Français",
    "Italiano",
    "Español",
    "Polski",
    "Português",
    "Nederlands",
    "Dansk",
    "Svenska",
    "Suomi",
    "Norsk",
  )
  for number, name in enumerate(names):
    y = (0.19 + 0.0655 * number) * h
    if name == "Español":
      draw.rounded_rectangle(
        [0.33 * w, y - 0.036 * h, 0.80 * w, y + 0.036 * h],
        0.01 * h,
        fill=(236, 242, 254),
        outline=(40, 60, 100),
        width=max(2, int(h / 250)),
      )
      draw.ellipse(
        [0.775 * w, y - 0.012 * h, 0.788 * w, y + 0.012 * h], fill=(25, 60, 120)
      )
    draw.text((0.35 * w, y), name, fill=ink, font=font(0.022), anchor="lm")
  draw.text(
    (0.845 * w, 0.09 * h),
    "easy",
    fill=(225, 110, 60),
    font=font(0.045, True),
    anchor="rm",
  )
  draw.text(
    (0.95 * w, 0.09 * h), "WMS", fill=(30, 70, 140), font=font(0.040, True), anchor="rm"
  )
  return {"colour": np.asarray(image.resize((size, h // k), Image.LANCZOS))}


def textures(fine: bool = False) -> dict[str, dict[str, np.ndarray]]:
  """All textures: colour in sRGB, normal and roughness linear, uint8 (high, wide,
  3)."""
  big = 2 if fine else 1
  return {
    "wood": wood(1024 * big),
    "paint": paint(256 * big),
    "coarse_paint": paint(256 * big, coarse=True),
    "leather": leather(256 * big),
    "foam": foam(1024 * big),
    "foam_worn": foam_worn(1024 * big),
    "ramp": ramp(1024 * big),
    "trim": trim(2048 * big),
    "ring_face": ring_face(64 * big * big),
    "ring_face_off": ring_face(64 * big * big, lit=False),
    "two_buttons": two_buttons(64 * big * big),
    "window": window(256 * big),
    "screen": screen(1024 * big),
  }


def _shrunk(image: np.ndarray, size: int) -> np.ndarray:
  if len(image) == size:
    return image
  return np.asarray(Image.fromarray(image).resize((size, size), Image.LANCZOS))


def sticker(size: int) -> dict[str, np.ndarray]:
  """A paper label, higher than wide, most of it a bar code."""
  high, k = size * 5 // 4, 4
  w, h = size * k, high * k
  rng = np.random.default_rng(7)
  image = Image.new("RGB", (w, h), (232, 226, 222))
  draw = ImageDraw.Draw(image)
  x = 0.12 * w
  while x < 0.86 * w:
    wide = rng.choice([1, 1, 2, 3]) * w / 110
    draw.rectangle([x, 0.20 * h, x + wide, 0.78 * h], fill=(30, 28, 30))
    x += wide + rng.choice([1, 1, 2]) * w / 110
  for x in np.linspace(0.14, 0.82, 16):
    draw.rectangle([x * w, 0.82 * h, (x + 0.025) * w, 0.865 * h], fill=(60, 58, 60))
  return {"colour": np.asarray(image.resize((size, high), Image.LANCZOS))}
