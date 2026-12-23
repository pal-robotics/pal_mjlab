"""What a real camera makes of the light: blur, exposure, colour, noise and tone."""

import torch
import warp as wp

from pal_mjlab.photoreal.room import srgb

_BINS, _PER_STOP, _DARKEST = 96, 4, -14
"""Of the histogram that measures the light: quarters of a stop, from 2^-14 to 2^10."""
_SETTLES = 0.3
"""Seconds in which the exposure makes up for 63% of a change, in stops."""
_MOST_GAIN = 32.0
_CHUNK = 64
"""Environments at a time, so that images in between take little memory."""
_TAPS = 9


class CameraModel:
  """The camera behind the lens, with settings of its own in every environment.

  Untouched, it changes nothing: light becomes sRGB, and 1 is white.
  """

  MEAN = 0.18
  """The mean light, linear, that the automatic exposure aims for."""

  def __init__(self, num_envs: int, device: str, seed: int = 0) -> None:
    def zeros(*shape: int) -> torch.Tensor:
      return torch.zeros((num_envs, *shape), device=device)

    self.automatic = zeros()
    """1 for automatic exposure, 0 to keep the light as it is."""
    self.exposure_bias = zeros()
    """Stops brighter than that."""
    self.white_balance = zeros(3) + 1
    """Multiplies red, green and blue."""
    self.noise = zeros(2)
    """Its variance per linear light, and its standard deviation in the dark."""
    self.blur = zeros()
    """Standard deviation of the lens blur, pixels. Up to 0.8."""
    self.exposure_time = zeros()
    """Seconds, during which motion smears."""
    self.tone = zeros()
    """Contrast: 0 for none, 1 for an S-shaped curve, negative to flatten."""
    self._gain = zeros() + 1
    self._next_gain = self._gain
    self._count = torch.zeros(num_envs, dtype=torch.int32, device=device)
    self._seed = seed

  def expose(
    self,
    linear: wp.array,
    velocity: wp.array | None,
    elapsed: torch.Tensor,
    active: wp.array,
    out: wp.array,
  ) -> None:
    """Take a picture. It counts, for the next one and its noise, once it is kept.

    Args:
      linear: vec3h (num_envs, height, width), the light, where 1 is white.
      velocity: vec2h (num_envs, height, width), pixels per second to the right and down.
        Without it nothing moves.
      elapsed: (num_envs,) seconds since the last picture. After infinitely many the
        exposure has settled, so that is how a new episode starts.
      active: int32 (num_envs,); environments at 0 keep their picture and their exposure.
      out: uint32 (num_envs, height, width), sRGB with red in the lowest byte.
    """
    device, (num_envs, height, width) = linear.device, linear.shape
    look = _Look()
    look.exposure = self._expose(linear, elapsed, active)
    look.balance = wp.from_torch(self.white_balance, dtype=wp.vec3)
    look.noise = wp.from_torch(self.noise, dtype=wp.vec2)
    look.tone, look.blur = wp.from_torch(self.tone), wp.from_torch(self.blur)
    look.time, look.count = (
      wp.from_torch(self.exposure_time),
      wp.from_torch(self._count),
    )
    look.seed = self._seed

    size = (min(_CHUNK, num_envs), height, width)
    if velocity is None:
      velocity = wp.zeros((1, 1, 1), dtype=wp.vec2h, device=device)
    sharp = wp.empty(size, dtype=wp.vec3h, device=device)
    for start in range(0, num_envs, _CHUNK):
      shape = (min(_CHUNK, num_envs - start), height, width)
      inputs = [linear, look, active, start]
      wp.launch(_blur, shape, inputs, [sharp], device=device)
      inputs = [sharp, velocity, look, active, start]
      wp.launch(_develop, shape, inputs, [out], device=device)

  def keep(self, env_ids: torch.Tensor) -> None:
    """Go on from the last picture of these environments, instead of taking it again.

    Args:
      env_ids: bool (num_envs,).
    """
    self._gain = torch.where(env_ids, self._next_gain, self._gain)
    self._count += env_ids

  def _expose(
    self, linear: wp.array, elapsed: torch.Tensor, active: wp.array
  ) -> wp.array:
    """What to multiply the light with, float32 (num_envs,)."""
    device, (num_envs, height, width) = linear.device, linear.shape
    levels = wp.zeros((num_envs, _BINS), dtype=wp.int32, device=device)
    every_other = (num_envs, (height + 1) // 2, (width + 1) // 2)
    wp.launch(_measure_light, every_other, [linear, active], [levels], device=device)
    wanted = wp.zeros(num_envs, dtype=wp.float32, device=device)
    wp.launch(_meter, num_envs, [levels, self.MEAN], [wanted], device=device)

    waited = 1 - torch.exp(-elapsed / _SETTLES)
    stops = torch.log2(wp.to_torch(wanted) / self._gain) * waited
    settled = self._gain * torch.exp2(stops)
    self._next_gain = torch.where(wp.to_torch(active) != 0, settled, self._gain)
    gain = torch.where(self.automatic != 0, self._next_gain, 1.0)
    return wp.from_torch(gain * torch.exp2(self.exposure_bias))


@wp.struct
class _Look:
  """`CameraModel`'s settings for kernels."""

  exposure: wp.array[wp.float32]
  balance: wp.array[wp.vec3]
  noise: wp.array[wp.vec2]
  tone: wp.array[wp.float32]
  blur: wp.array[wp.float32]
  time: wp.array[wp.float32]
  count: wp.array[wp.int32]
  seed: wp.int32


@wp.kernel
def _measure_light(
  linear: wp.array3d[wp.vec3h],
  active: wp.array[wp.int32],
  levels: wp.array2d[wp.int32],
):
  i, row, column = wp.tid()
  if active[i] == 0:
    return
  light = wp.vec3(linear[i, 2 * row, 2 * column])
  bright = wp.dot(light, wp.vec3(0.2126, 0.7152, 0.0722))
  stops = wp.log2(wp.max(bright, 1e-9)) - wp.float32(_DARKEST)
  level = wp.clamp(wp.int32(wp.floor(stops * wp.float32(_PER_STOP))), 0, _BINS - 1)
  wp.atomic_add(levels, i, level, 1)


@wp.kernel
def _meter(levels: wp.array2d[wp.int32], mean: wp.float32, gain: wp.array[wp.float32]):
  """The gain that brings the mean light to `mean`, where nothing gets brighter than 1."""
  i = wp.tid()
  pixels = wp.int32(0)
  for level in range(_BINS):
    pixels += levels[i, level]
  low, high = -wp.log2(wp.float32(_MOST_GAIN)), wp.log2(wp.float32(_MOST_GAIN))
  for _ in range(16):
    middle = 0.5 * (low + high)
    total = wp.float32(0.0)
    for level in range(1, _BINS):  # the first is black
      stops = (wp.float32(level) + 0.5) / wp.float32(_PER_STOP) + wp.float32(_DARKEST)
      total += wp.float32(levels[i, level]) * wp.min(wp.pow(2.0, stops + middle), 1.0)
    if total < mean * wp.float32(pixels):
      low = middle
    else:
      high = middle
  gain[i] = wp.pow(2.0, 0.5 * (low + high))


@wp.kernel
def _blur(
  linear: wp.array3d[wp.vec3h],
  look: _Look,
  active: wp.array[wp.int32],
  start: wp.int32,
  out: wp.array3d[wp.vec3h],
):
  """What the lens does: a small Gaussian."""
  k, row, column = wp.tid()
  i = start + k
  if active[i] == 0:
    return
  if look.blur[i] <= 0.0:
    out[k, row, column] = linear[i, row, column]
    return
  total, weights = wp.vec3(0.0), wp.float32(0.0)
  for n in range(25):
    down, right = n // 5 - 2, n % 5 - 2
    square = wp.float32(down * down + right * right)
    weight = wp.exp(-0.5 * square / (look.blur[i] * look.blur[i]))
    y = wp.clamp(row + down, 0, linear.shape[1] - 1)
    x = wp.clamp(column + right, 0, linear.shape[2] - 1)
    total += weight * wp.vec3(linear[i, y, x])
    weights += weight
  out[k, row, column] = wp.vec3h(total / weights)


@wp.func
def _between(
  light: wp.array3d[wp.vec3h], k: wp.int32, y: wp.float32, x: wp.float32
) -> wp.vec3:
  """The light at a point between the centres of pixels."""
  height, width = light.shape[1], light.shape[2]
  y, x = (
    wp.clamp(y, 0.0, wp.float32(height - 1)),
    wp.clamp(x, 0.0, wp.float32(width - 1)),
  )
  top, left = wp.int32(y), wp.int32(x)
  below, right = wp.min(top + 1, height - 1), wp.min(left + 1, width - 1)
  u, v = x - wp.float32(left), y - wp.float32(top)
  upper = wp.lerp(wp.vec3(light[k, top, left]), wp.vec3(light[k, top, right]), u)
  lower = wp.lerp(wp.vec3(light[k, below, left]), wp.vec3(light[k, below, right]), u)
  return wp.lerp(upper, lower, v)


@wp.kernel
def _develop(
  light: wp.array3d[wp.vec3h],
  velocity: wp.array3d[wp.vec2h],
  look: _Look,
  active: wp.array[wp.int32],
  start: wp.int32,
  out: wp.array3d[wp.uint32],
):
  """Smear by the motion, then expose, balance, add noise and pack."""
  k, row, column = wp.tid()
  i = start + k
  if active[i] == 0:
    return
  seen = wp.vec3(light[k, row, column])
  if look.time[i] > 0.0 and velocity.shape[2] == light.shape[2]:
    way = look.time[i] * wp.vec2(velocity[i, row, column])
    if wp.length(way) > 0.1:
      seen = wp.vec3(0.0)
      for n in range(_TAPS):
        part = (wp.float32(n) + 0.5) / wp.float32(_TAPS) - 0.5
        y = wp.float32(row) + part * way[1]
        x = wp.float32(column) + part * way[0]
        seen += _between(light, k, y, x) / wp.float32(_TAPS)
  seen = look.exposure[i] * wp.cw_mul(seen, look.balance[i])

  # By environment, picture and pixel, so that others do not matter.
  picture = wp.rand_init(look.seed, i)
  state = wp.rand_init(wp.int32(wp.randu(picture) >> wp.uint32(1)) ^ look.count[i], row)
  state = wp.rand_init(wp.int32(wp.randu(state) >> wp.uint32(1)), column)
  shot, read = look.noise[i][0], look.noise[i][1]
  packed = wp.uint32(255) << wp.uint32(24)
  for c in range(3):
    value = seen[c]
    if shot > 0.0 or read > 0.0:
      value += wp.sqrt(wp.max(value, 0.0) * shot + read * read) * wp.randn(state)
    value = srgb(value)
    if look.tone[i] != 0.0:
      curved = value * value * (3.0 - 2.0 * value)
      value += look.tone[i] * (curved - value)
    packed |= wp.uint32(255.0 * value + 0.5) << wp.uint32(8 * c)
  out[i, row, column] = packed
