"""The room behind the robot: panoramas on the GPU, looked up ray by ray."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from pal_mjlab.photoreal.cubemap import FACE_PIXELS, face_pixel, srgb_to_linear
from pal_mjlab.photoreal.scene_pack import PROBE_OFFSETS, ScenePack

if TYPE_CHECKING:
  from pal_mjlab.photoreal.foreground import Foreground

_PROBES = len(PROBE_OFFSETS)
_PerProbe = wp.types.vector(_PROBES, wp.float32)
_HOLE = 20.0
"""Distance given to the holes of a scan, metres."""


@wp.struct
class _Panoramas:
  colour: wp.array4d[wp.uint32]  # sRGB, red in the lowest byte
  distance: wp.array4d[wp.float16]
  position: wp.array[wp.vec3]
  to_linear: wp.array[wp.float32]


class RoomPool:
  """The spots of several scene packs, in GPU memory."""

  def __init__(
    self, packs: Sequence[Path], num_spots: int = 128, device: str = "cuda:0"
  ) -> None:
    """Take the first spot of every pack, then the second, until there are `num_spots`."""
    loaded = [ScenePack.load(Path(folder)) for folder in packs]
    most = max(len(pack.spot_xy) for pack in loaded)
    chosen = [(p, i) for i in range(most) for p in loaded if i < len(p.spot_xy)]
    chosen = chosen[:num_spots]
    self.num_spots = len(chosen)
    self.clear_headings = torch.tensor(
      np.array([pack.clear_headings[i] for pack, i in chosen]), device=device
    )
    points = np.array([[*pack.spot_xy[i], pack.floor_z] for pack, i in chosen])
    self.spot_points = wp.array(points.astype("f4"), dtype=wp.vec3, device=device)

    n, count = FACE_PIXELS, _PROBES * len(chosen)
    images = _Panoramas()
    images.colour = wp.empty((count, 6, n, n), dtype=wp.uint32, device=device)
    images.distance = wp.empty((count, 6, n, n), dtype=wp.float16, device=device)
    positions = np.empty((count, 3), np.float32)
    for spot, (pack, i) in enumerate(chosen):
      here = slice(spot * _PROBES, (spot + 1) * _PROBES)
      there = slice(i * _PROBES, (i + 1) * _PROBES)
      rgb = pack.probes.rgb[there].astype(np.uint32)
      packed = rgb[..., 0] | rgb[..., 1] << 8 | rgb[..., 2] << 16
      images.colour[here].assign(packed)
      images.distance[here].assign(np.ascontiguousarray(pack.probes.distance[there]))
      positions[here] = pack.probes.position[there]
    images.position = wp.array(positions, dtype=wp.vec3, device=device)
    levels = srgb_to_linear(np.arange(256) / 255).astype(np.float32)
    images.to_linear = wp.array(levels, device=device)
    self.panoramas = images

  def equirect(self, spot: int, height: int = 128) -> np.ndarray:
    """What lights a robot at this spot, laid out as `Foreground` wants its maps."""
    device = self.spot_points.device
    light = wp.zeros((height, 2 * height), dtype=wp.vec3, device=device)
    inputs = [self.panoramas, spot * _PROBES]
    wp.launch(_unroll, light.shape, inputs, [light], device=device)
    return light.numpy()


class EnvRooms:
  """Which spot each environment stands on, and how it is turned."""

  def __init__(self, num_envs: int, device: str) -> None:
    self.spot = wp.full(num_envs, -1, dtype=wp.int32, device=device)
    """-1 until one is drawn."""
    self.yaw = wp.zeros(num_envs, dtype=wp.float32, device=device)
    """Turns the simulation into the room, radians about the vertical."""
    self.origin = wp.zeros(num_envs, dtype=wp.vec3, device=device)
    """The point of the world that lands on the spot: on the floor, under the camera."""


def draw_room(
  pool: RoomPool,
  rooms: EnvRooms,
  cam_pos: wp.array,
  cam_mat: wp.array,
  fovy: wp.array,
  foreground: "Foreground",
  active: wp.array,
  out: wp.array,
  samples: int = 2,
) -> None:
  """Finish the images: the foreground, and the room wherever it leaves some of a pixel.

  Args:
    cam_pos: vec3 (num_envs,), in the world.
    cam_mat: mat33 (num_envs,), camera to world.
    fovy: float32 (num_envs,) or (1,), vertical, degrees.
    active: int32 (num_envs,); environments at 0 keep their image.
    out: uint32 (num_envs, height, width), sRGB with red in the lowest byte.
    samples: rays per pixel, along each side.
  """
  wp.launch(
    _draw_room,
    out.shape,
    [
      pool.panoramas,
      pool.spot_points,
      rooms.spot,
      rooms.yaw,
      rooms.origin,
      cam_pos,
      cam_mat,
      fovy,
      foreground.linear,
      foreground.coverage,
      active,
      samples,
    ],
    [out],
    device=out.device,
  )


@wp.func
def _distance_at(images: _Panoramas, probe: wp.int32, direction: wp.vec3) -> wp.float32:
  n = images.distance.shape[2]
  pixel = face_pixel(direction, n)
  column = wp.clamp(wp.int32(wp.round(pixel[1])), 0, n - 1)
  row = wp.clamp(wp.int32(wp.round(pixel[2])), 0, n - 1)
  distance = wp.float32(images.distance[probe, wp.int32(pixel[0]), row, column])
  return wp.where(distance > 0.0, distance, _HOLE)


@wp.func
def _light(
  images: _Panoramas, probe: wp.int32, face: wp.int32, row: wp.int32, column: wp.int32
) -> wp.vec3:
  packed = images.colour[probe, face, row, column]
  return wp.vec3(
    images.to_linear[wp.int32(packed & wp.uint32(255))],
    images.to_linear[wp.int32((packed >> wp.uint32(8)) & wp.uint32(255))],
    images.to_linear[wp.int32((packed >> wp.uint32(16)) & wp.uint32(255))],
  )


@wp.func
def _colour_at(images: _Panoramas, probe: wp.int32, direction: wp.vec3) -> wp.vec3:
  n = images.colour.shape[2]
  pixel = face_pixel(direction, n)
  face = wp.int32(pixel[0])
  left = wp.clamp(wp.int32(wp.floor(pixel[1])), 0, n - 2)
  top = wp.clamp(wp.int32(wp.floor(pixel[2])), 0, n - 2)
  u, v = pixel[1] - wp.float32(left), pixel[2] - wp.float32(top)
  upper = wp.lerp(
    _light(images, probe, face, top, left),
    _light(images, probe, face, top, left + 1),
    u,
  )
  lower = wp.lerp(
    _light(images, probe, face, top + 1, left),
    _light(images, probe, face, top + 1, left + 1),
    u,
  )
  return wp.lerp(upper, lower, v)


@wp.func
def _hit(
  images: _Panoramas, probe: wp.int32, start: wp.vec3, direction: wp.vec3
) -> wp.vec2:
  """How far a ray goes until it meets what the panorama saw, and by how much it misses.

  `start` is relative to the panorama's centre. The miss is a fraction of the distance;
  it is large where something hides that part of the room from the panorama.
  """
  t = _distance_at(images, probe, direction)
  for _ in range(4):
    point = start + direction * t
    t = wp.max(0.05, t + _distance_at(images, probe, point) - wp.length(point))
  point = start + direction * t
  away = wp.length(point)
  return wp.vec2(t, wp.abs(_distance_at(images, probe, point) - away) / away)


@wp.func
def _look(
  images: _Panoramas, spot: wp.int32, camera: wp.vec3, direction: wp.vec3
) -> wp.vec3:
  """Linear colour of the room along a ray, from the panoramas that see where it ends.

  What a panorama says is right if the point it gives is on a surface it sees. The nearest
  such point is where the ray ends, whichever panorama found it. If none did, the closest
  panorama has the best guess.
  """
  away, miss = _PerProbe(), _PerProbe()
  end, closest = wp.float32(1e9), wp.float32(1e9)
  for i in range(_PROBES):
    start = camera - images.position[spot * _PROBES + i]
    hit = _hit(images, spot * _PROBES + i, start, direction)
    away[i] = hit[0]
    miss[i] = hit[1]
    closest = wp.min(closest, wp.length_sq(start))
    if hit[1] < 0.01:
      end = wp.min(end, hit[0])

  colour, total = wp.vec3(0.0), wp.float32(0.0)
  for i in range(_PROBES):
    start = camera - images.position[spot * _PROBES + i]
    guess = end > 1e8 and wp.length_sq(start) <= closest
    if guess or (miss[i] < 0.01 and away[i] < 1.03 * end):
      weight = 1.0 / (wp.length_sq(start) + 1e-6)
      colour += weight * _colour_at(
        images, spot * _PROBES + i, start + direction * away[i]
      )
      total += weight
  return colour / total


@wp.func
def _srgb8(light: wp.float32) -> wp.uint32:
  x = wp.clamp(light, 0.0, 1.0)
  curved = wp.where(x <= 0.0031308, 12.92 * x, 1.055 * wp.pow(x, 1.0 / 2.4) - 0.055)
  return wp.uint32(255.0 * curved + 0.5)


@wp.kernel
def _draw_room(
  images: _Panoramas,
  spot_points: wp.array[wp.vec3],
  spots: wp.array[wp.int32],
  yaws: wp.array[wp.float32],
  origins: wp.array[wp.vec3],
  cam_pos: wp.array[wp.vec3],
  cam_mat: wp.array[wp.mat33],
  fovy: wp.array[wp.float32],
  linear: wp.array3d[wp.vec3],
  coverage: wp.array3d[wp.float32],
  active: wp.array[wp.int32],
  samples: wp.int32,
  out: wp.array3d[wp.uint32],
):
  i, row, column = wp.tid()
  if active[i] == 0:
    return
  light = linear[i, row, column]
  covered = coverage[i, row, column]
  spot = spots[i]
  if covered < 1.0 and spot >= 0:
    height, width = wp.float32(out.shape[1]), wp.float32(out.shape[2])
    half = wp.tan(0.5 * wp.radians(fovy[i % fovy.shape[0]])) / (0.5 * height)
    into_room = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaws[i])
    camera = spot_points[spot] + wp.quat_rotate(into_room, cam_pos[i] - origins[i])
    room = wp.vec3(0.0)
    for k in range(samples * samples):
      right = (wp.float32(k % samples) + 0.5) / wp.float32(samples)
      down = (wp.float32(k // samples) + 0.5) / wp.float32(samples)
      x = (wp.float32(column) + right - 0.5 * width) * half
      y = (0.5 * height - wp.float32(row) - down) * half
      direction = wp.normalize(cam_mat[i] @ wp.vec3(x, y, -1.0))
      room += _look(images, spot, camera, wp.quat_rotate(into_room, direction))
    light += (1.0 - covered) / wp.float32(samples * samples) * room
  out[i, row, column] = (
    _srgb8(light[0])
    | (_srgb8(light[1]) << wp.uint32(8))
    | (_srgb8(light[2]) << wp.uint32(16))
    | (wp.uint32(255) << wp.uint32(24))
  )


@wp.kernel
def _unroll(images: _Panoramas, probe: wp.int32, light: wp.array2d[wp.vec3]):
  """A panorama as a map: the top row looks up, the centre column along +x, +y to its left."""
  row, column = wp.tid()
  height = wp.float32(light.shape[0])
  total = wp.vec3(0.0)
  for i in range(4):
    for j in range(4):
      down = (wp.float32(row) + (wp.float32(i) + 0.5) / 4.0) / height * wp.pi
      left = wp.pi - (wp.float32(column) + (wp.float32(j) + 0.5) / 4.0) / height * wp.pi
      across = wp.sin(down)
      direction = wp.vec3(across * wp.cos(left), across * wp.sin(left), wp.cos(down))
      total += _colour_at(images, probe, direction)
  light[row, column] = total / 16.0
