"""The room behind the robot: panoramas on the GPU, looked up ray by ray."""

from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from pal_mjlab.photoreal.cubemap import (
  FACE_PIXELS,
  face_directions,
  face_pixel,
  srgb_to_linear,
)
from pal_mjlab.photoreal.light import (
  PEAK,
  MainLight,
  glowing,
  is_near_white,
  map_directions,
  split_light,
  whiteness,
)
from pal_mjlab.photoreal.scene_pack import PROBE_OFFSETS, ScenePack

if TYPE_CHECKING:
  from pal_mjlab.photoreal.foreground import Foreground
  from pal_mjlab.photoreal.shadows import SceneShadows

PROBES = len(PROBE_OFFSETS)
_PerProbe = wp.types.vector(PROBES, wp.float32)
_HOLE = 20.0
"""Distance given to the holes of a scan, metres. What the scan has can be farther."""
NOWHERE = 1e9
_RIM = 3
"""Side of the square of pixels in which something nearer spoils a colour."""
_TABLE_HEIGHT = 0.9
_BOUNCE = 0.35
"""Share of the light that things in the way pass on themselves."""
_LAMP_ROWS = 256
"""Height of the maps in which lamps and windows are told from other white things."""
_DIMMEST_WHITE = 0.6
"""A scan whose brightest parts are darker than this shows no lamp or window."""
wp.set_module_options(
  {"max_unroll": 0}
)  # else the walk along a ray takes minutes to compile


@wp.struct
class Panoramas:
  # sRGB, red in the lowest byte. Of the highest, the lowest bit says that it is a rim, see
  # _mark_rims, and the others how much it glows, see _mark_lamps.
  colour: wp.array4d[wp.uint32]
  distance: wp.array4d[wp.float16]
  position: wp.array[wp.vec3]
  nearest: wp.array[wp.float32]  # the smallest distance in each panorama
  to_linear: wp.array[wp.float32]


@wp.struct
class RoomLights:
  """What lights each spot, in the room's axes."""

  towards: wp.array[wp.vec3]
  angle: wp.array[wp.float32]  # of the main light, radians, 0 where there is none
  main: wp.array[wp.vec3]  # what it gives a surface that faces it
  rest: wp.array[wp.vec3]  # what the rest of the room gives any surface, about
  radiance: wp.array3d[wp.float32]  # how bright the rest is, as a small map


Group = tuple[str, int, float]
"""Some packs that follow each other and are one background: its name, how many they are, and how
often it comes up, relative to the others."""

SPOT_MB = 33
"""GPU memory that one spot takes."""


def _hold(most: int, spots: Sequence[int], shares: Sequence[float]) -> list[int]:
  """How many of its spots each group keeps, if there is only space for so many: as its share
  says. What a group does not need is for the others."""
  held = [0] * len(spots)
  for _ in range(min(most, sum(spots))):
    short = [group for group, count in enumerate(spots) if held[group] < count]
    held[min(short, key=lambda group: (held[group] + 1) / shares[group])] += 1
  return held


class RoomPool:
  """The spots of several scene packs, in GPU memory."""

  def __init__(
    self,
    packs: Sequence[Path],
    num_spots: int = 128,
    device: str = "cuda:0",
    groups: Sequence[Group] = (),
  ) -> None:
    self._most, self._device = num_spots, device
    self.load(packs, groups)

  def load(self, packs: Sequence[Path], groups: Sequence[Group] = ()) -> None:
    """Take the first spot of every pack, then the second, until there are `num_spots`. If
    that is not all, every group keeps as many as its share allows.

    What was there before is gone. Without groups, all packs are one.
    """
    if not packs:
      raise ValueError("no scene packs were given: bake_scene makes them from scans")
    device = self._device
    for known in ("panoramas", "lights", "light_table"):
      self.__dict__.pop(known, None)
    loaded = [ScenePack.load(Path(folder)) for folder in packs]
    groups = groups or [("rooms", len(loaded), 1.0)]
    if sum(count for _, count, _ in groups) != len(loaded):
      raise ValueError(f"{groups} are not groups of {len(loaded)} packs")
    spots, rest = [], iter(loaded)
    for _, count, _ in groups:
      group = [next(rest) for _ in range(count)]
      most = max(len(pack.spot_xy) for pack in group)
      spots.append([(p, i) for i in range(most) for p in group if i < len(p.spot_xy)])
    self.shares = torch.tensor([share for *_, share in groups], device=device)
    """How often each group comes up, relative to the others."""
    held = _hold(self._most, [len(one) for one in spots], self.shares.tolist())
    chosen = [
      spot for one, most in zip(spots, held, strict=True) for spot in one[:most]
    ]
    self.num_spots = len(chosen)
    self.group_of_spot = torch.arange(len(held), device=device).repeat_interleave(
      torch.tensor(held, device=device)
    )
    parts = zip(groups, held, spots, strict=True)
    self.summary = f"{len(chosen)} of {sum(map(len, spots))} places (" + ", ".join(
      f"{name} {most} of {len(one)}" for (name, *_), most, one in parts
    )
    self.summary += f"), {len(chosen) * SPOT_MB / 1000:.1f} GB"
    """What is held, in words."""
    self.clear_headings = torch.tensor(
      np.array([pack.clear_headings[i] for pack, i in chosen]), device=device
    )
    number = {id(pack): number for number, pack in enumerate(loaded)}
    self.pack_of_spot = [number[id(pack)] for pack, _ in chosen]
    """For each spot, which of the packs it is from."""
    self.belongs_to = [pack.belongs_to for pack, _ in chosen]
    """For each spot, the thing that its room belongs to, or ""."""
    points = np.array([[*pack.spot_xy[i], pack.floor_z] for pack, i in chosen])
    self.spot_points = wp.array(points.astype("f4"), dtype=wp.vec3, device=device)

    n, count = FACE_PIXELS, PROBES * len(chosen)
    images = Panoramas()
    images.colour = wp.empty((count, 6, n, n), dtype=wp.uint32, device=device)
    images.distance = wp.empty((count, 6, n, n), dtype=wp.float16, device=device)
    positions = np.empty((count, 3), np.float32)
    nearest = np.empty(count, np.float32)
    for spot, (pack, i) in enumerate(chosen):
      here = slice(spot * PROBES, (spot + 1) * PROBES)
      there = slice(i * PROBES, (i + 1) * PROBES)
      rgb = pack.probes.rgb[there].astype(np.uint32)
      packed = rgb[..., 0] | rgb[..., 1] << 8 | rgb[..., 2] << 16
      images.colour[here].assign(packed)
      distance = np.ascontiguousarray(pack.probes.distance[there])
      images.distance[here].assign(distance)
      nearest[here] = np.where(distance > 0, distance, _HOLE).min((1, 2, 3))
      positions[here] = pack.probes.position[there]
    shape = images.colour.shape
    wp.launch(_mark_rims, shape, [images.distance], [images.colour], device=device)
    images.position = wp.array(positions, dtype=wp.vec3, device=device)
    images.nearest = wp.array(nearest, dtype=wp.float32, device=device)
    levels = srgb_to_linear(np.arange(256) / 255).astype(np.float32)
    images.to_linear = wp.array(levels, device=device)
    whites = {id(pack): _white(pack) for pack in loaded}
    self.panoramas = images
    self._find_lamps([whites[id(pack)] for pack, _ in chosen])

  def chances(self, allowed: torch.Tensor) -> torch.Tensor:
    """How often each spot comes up, (num_spots,), if only those `allowed` do: first a group is
    drawn by its share, of those that have any, and then one of its spots."""
    group = self.group_of_spot
    count = torch.zeros_like(self.shares).index_add(0, group, allowed.to(self.shares))
    chance = allowed * self.shares[group] / count[group].clamp(min=1)
    return chance / chance.sum()

  def _find_lamps(self, whites: Sequence[float]) -> None:
    """Mark what can be made brighter than the scan could store, for every spot.

    Args:
      whites: how bright that is, for each spot.
    """
    images, device = self.panoramas, self.spot_points.device
    lamps = np.array(
      [
        glowing(is_near_white(self._unrolled(spot, 1.0, _LAMP_ROWS)[..., :3], white))
        for spot, white in enumerate(whites)
      ]
    )
    towards = wp.array(face_directions().astype("f4"), dtype=wp.vec3, device=device)
    inputs = [
      images.distance,
      images.position,
      images.to_linear,
      wp.array(whites, dtype=wp.float32, device=device),
      wp.array(lamps, dtype=wp.bool, device=device),
      towards,
    ]
    wp.launch(_mark_lamps, images.colour.shape, inputs, [images.colour], device=device)

  @cached_property
  def lights(self) -> list[tuple[np.ndarray, MainLight | None]]:
    """What lights a robot at each spot: a map, and the main light, which it leaves out.

    The map is what the camera's place sees. The main light comes from where it is for a table
    below the camera, about 10 degrees higher for a window 3 m away.
    """
    lights = []
    for spot in range(self.num_spots):
      rest, light = split_light(self.equirect(spot, PEAK))
      if light is not None:
        away = self._distance_of(spot, light)
        x, y, z = away * light.direction
        up = self.panoramas.position.numpy()[spot * PROBES, 2]
        up -= self.spot_points.numpy()[spot, 2] + _TABLE_HEIGHT
        seen_from_table = np.array([x, y, z + up])
        seen_from_table /= np.linalg.norm(seen_from_table)
        light = replace(light, direction=seen_from_table)
      lights.append((rest, light))
    return lights

  @cached_property
  def light_table(self) -> RoomLights:
    """`lights` for kernels."""
    device, table = self.spot_points.device, RoomLights()
    maps = np.array([rest for rest, _ in self.lights])
    none = MainLight(np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.0)
    main = [light or none for _, light in self.lights]
    towards = np.array([light.direction for light in main], np.float32)
    colour = np.array([light.colour for light in main], np.float32)
    angle = np.radians([light.angle for light in main]).astype(np.float32)
    _, area = map_directions(maps.shape[1])
    mean = np.einsum("srcx,rc->sx", maps, area) / (4 * np.pi)
    coarse = maps.mean(-1).reshape(len(maps), 16, maps.shape[1] // 16, 32, -1)
    table.towards = wp.array(towards, dtype=wp.vec3, device=device)
    table.main = wp.array(colour, dtype=wp.vec3, device=device)
    table.angle = wp.array(angle, device=device)
    table.rest = wp.array((np.pi * mean).astype("f4"), dtype=wp.vec3, device=device)
    table.radiance = wp.array(coarse.mean((2, 4)).astype("f4"), device=device)
    return table

  def _distance_of(self, spot: int, light: MainLight) -> float:
    """How far a light is from the camera, metres; a hole counts as far away."""
    rng = np.random.default_rng(0)
    beside = np.tan(np.radians(light.angle) / 4) * rng.uniform(-1, 1, (256, 3))
    towards = wp.array((light.direction + beside).astype("f4"), dtype=wp.vec3)
    found = wp.zeros(256, dtype=wp.float32, device=self.spot_points.device)
    inputs = [self.panoramas, spot * PROBES, towards.to(found.device)]
    wp.launch(_measure, 256, inputs, [found], device=found.device)
    return float(np.median(found.numpy()))

  def equirect(self, spot: int, peak: float = 1.0, height: int = 128) -> np.ndarray:
    """The light at this spot, laid out as `Foreground` wants its maps.

    Lamps and windows become `peak` times brighter than the scan could store. Scans often
    lack the ceiling. Such gaps are as bright as the rest of the room.
    """
    colour, seen = np.split(self._unrolled(spot, peak, height), [3], axis=2)
    area = np.sin((np.arange(height) + 0.5) / height * np.pi)[:, None, None]
    # Of what the scan stored: a gap is no lamp.
    stored = self._unrolled(spot, 1.0, height)[..., :3]
    mean = (area * stored).sum((0, 1)) / (area * seen).sum()
    return (colour + (1 - seen) * mean).astype(np.float32)

  def _unrolled(self, spot: int, peak: float, height: int) -> np.ndarray:
    """(height, 2 height, 4): the colour of what the scan has, and how much it covers."""
    device = self.spot_points.device
    light = wp.zeros((height, 2 * height), dtype=wp.vec4, device=device)
    inputs = [self.panoramas, spot * PROBES, peak]
    wp.launch(_unroll, light.shape, inputs, [light], device=device)
    return light.numpy()


def _white(pack: ScenePack) -> float:
  """How bright, linear, the parts are that a scan could not store any brighter."""
  seen = np.asarray(pack.probes.distance) > 0
  red, green, blue = np.moveaxis(np.asarray(pack.probes.rgb), -1, 0)
  # Channel by channel, which is 10 times faster than min(-1).
  darkest_channel = np.minimum(np.minimum(red, green), blue)[seen]
  return max(
    float(srgb_to_linear(np.percentile(darkest_channel, 99.9) / 255)), _DIMMEST_WHITE
  )


@wp.kernel
def _measure(
  images: Panoramas,
  probe: wp.int32,
  directions: wp.array[wp.vec3],
  found: wp.array[wp.float32],
):
  i = wp.tid()
  found[i] = _distance_at(images, probe, directions[i])


class EnvRooms:
  """Which spot each environment stands on, and how it is turned."""

  def __init__(self, num_envs: int, device: str) -> None:
    self.spot = wp.full(num_envs, -1, dtype=wp.int32, device=device)
    """-1 until one is drawn."""
    self.yaw = wp.zeros(num_envs, dtype=wp.float32, device=device)
    """Turns the simulation into the room, radians about the vertical."""
    self.origin = wp.zeros(num_envs, dtype=wp.vec3, device=device)
    """The point of the world that lands on the spot: on the floor, under the camera."""
    self.towards = wp.zeros(num_envs, dtype=wp.vec3, device=device)
    """Where the main light is, in the room. Zeros: where it was found."""


def draw_room(
  pool: RoomPool,
  rooms: EnvRooms,
  cam_pos: wp.array,
  cam_mat: wp.array,
  fovy: wp.array,
  foreground: "Foreground",
  chosen: wp.array,
  out: wp.array,
  samples: int = 2,
  shadows: "SceneShadows | None" = None,
  peak: float = 1.0,
) -> tuple["Cameras", wp.array]:
  """Finish the images: the foreground, and the room wherever it leaves some of a pixel.

  Args:
    cam_pos: vec3 (num_envs,), in the world.
    cam_mat: mat33 (num_envs,), camera to world.
    fovy: float32 (num_envs,) or (1,), vertical, degrees.
    chosen: int32 (k,), the environments to draw. The others keep their image.
    out: vec3h (num_envs, height, width), linear light, 1 is white.
    samples: rays per pixel, along each side.
    shadows: what the simulation shades. Without it nothing is.
    peak: how much brighter lamps and windows are than the scan could store.

  Returns:
    The cameras, and float32 (num_envs, height, width), how far the room is at the centre of
    every pixel that shows it, for the environments that were drawn.
  """
  cameras = Cameras()
  cameras.spot_points = pool.spot_points
  cameras.spot, cameras.yaw, cameras.origin = rooms.spot, rooms.yaw, rooms.origin
  cameras.towards = rooms.towards
  cameras.position, cameras.rotation, cameras.fovy = cam_pos, cam_mat, fovy
  shown = [pool.panoramas, cameras]
  coverage, device = foreground.coverage, out.device
  ends = wp.full(out.shape, NOWHERE, dtype=wp.float32, device=device)
  size = (len(chosen), *out.shape[1:])
  wp.launch(_find_ends, size, [*shown, coverage, chosen], [ends], device=device)
  seen = [foreground.linear, coverage, chosen, ends, samples, peak]
  if shadows is None:
    wp.launch(_draw_room, size, [*shown, *seen], [out], device=device)
    return cameras, ends
  shade = shadows.cast(pool, cameras, foreground, ends, chosen)
  lit = [foreground.distance, foreground.indirect, foreground.normal]
  shaded = [shade, pool.light_table, *lit]
  inputs = [*shown, *seen, *shaded]
  wp.launch(_draw_shaded_room, size, inputs, [out], device=device)
  return cameras, ends


def all_of(num_envs: int, device: str) -> wp.array:
  """Every environment, for functions that draw only the ones that are chosen."""
  return wp.array(np.arange(num_envs), dtype=wp.int32, device=device)


def pack_srgb(linear: wp.array, chosen: wp.array, out: wp.array) -> None:
  """Turn linear light into sRGB, uint32 with red in the lowest byte."""
  size = (len(chosen), *out.shape[1:])
  wp.launch(_pack_srgb, size, [linear, chosen], [out], device=out.device)


@wp.func
def _scanned_at(images: Panoramas, probe: wp.int32, direction: wp.vec3) -> wp.float32:
  """The distance of what the scan has in a direction, 0 in a hole."""
  n = images.distance.shape[2]
  pixel = face_pixel(direction, n)
  column = wp.clamp(wp.int32(wp.round(pixel[1])), 0, n - 1)
  row = wp.clamp(wp.int32(wp.round(pixel[2])), 0, n - 1)
  return wp.float32(images.distance[probe, wp.int32(pixel[0]), row, column])


@wp.func
def _distance_at(images: Panoramas, probe: wp.int32, direction: wp.vec3) -> wp.float32:
  scanned = _scanned_at(images, probe, direction)
  return wp.where(scanned > 0.0, scanned, _HOLE)


@wp.func
def _unpack(packed: wp.uint32, to_linear: wp.array[wp.float32]) -> wp.vec3:
  return wp.vec3(
    to_linear[wp.int32(packed & wp.uint32(255))],
    to_linear[wp.int32((packed >> wp.uint32(8)) & wp.uint32(255))],
    to_linear[wp.int32((packed >> wp.uint32(16)) & wp.uint32(255))],
  )


@wp.func
def _light(
  images: Panoramas,
  probe: wp.int32,
  face: wp.int32,
  row: wp.int32,
  column: wp.int32,
  peak: wp.float32,
) -> wp.vec3:
  """Of one pixel. Lamps and windows are up to `peak` times brighter than was stored."""
  packed = images.colour[probe, face, row, column]
  glow = wp.float32(packed >> wp.uint32(25)) / 127.0
  return (1.0 + (peak - 1.0) * glow) * _unpack(packed, images.to_linear)


@wp.func
def _colour_at(
  images: Panoramas, probe: wp.int32, direction: wp.vec3, peak: wp.float32
) -> wp.vec3:
  n = images.colour.shape[2]
  pixel = face_pixel(direction, n)
  face = wp.int32(pixel[0])
  left = wp.clamp(wp.int32(wp.floor(pixel[1])), 0, n - 2)
  top = wp.clamp(wp.int32(wp.floor(pixel[2])), 0, n - 2)
  u, v = pixel[1] - wp.float32(left), pixel[2] - wp.float32(top)
  upper = wp.lerp(
    _light(images, probe, face, top, left, peak),
    _light(images, probe, face, top, left + 1, peak),
    u,
  )
  lower = wp.lerp(
    _light(images, probe, face, top + 1, left, peak),
    _light(images, probe, face, top + 1, left + 1, peak),
    u,
  )
  return wp.lerp(upper, lower, v)


@wp.kernel
def _mark_rims(distance: wp.array4d[wp.float16], colour: wp.array4d[wp.uint32]):
  """Mark the pixels right beside something nearer.

  Things in a scan fade out at their rims, so these pixels have some of its colour.
  """
  probe, face, row, column = wp.tid()
  n = distance.shape[2]
  here, nearest = wp.float32(distance[probe, face, row, column]), wp.float32(1e9)
  for k in range(_RIM * _RIM):
    i = wp.clamp(row + k // _RIM - _RIM // 2, 0, n - 1)
    j = wp.clamp(column + k % _RIM - _RIM // 2, 0, n - 1)
    beside = wp.float32(distance[probe, face, i, j])
    if beside > 0.0:
      nearest = wp.min(nearest, beside)
  if nearest < 0.9 * here:
    colour[probe, face, row, column] |= wp.uint32(1) << wp.uint32(24)


@wp.kernel
def _mark_lamps(
  distance: wp.array4d[wp.float16],
  position: wp.array[wp.vec3],
  to_linear: wp.array[wp.float32],
  whites: wp.array[wp.float32],
  lamps: wp.array3d[wp.bool],
  towards: wp.array3d[wp.vec3],
  colour: wp.array4d[wp.uint32],
):
  """Mark how much each pixel glows, from 0 to 127, where the spot's map has a lamp.

  The map is what the spot's first panorama sees, so the others look where their pixels are
  from there.
  """
  probe, face, row, column = wp.tid()
  spot = probe // PROBES
  packed = colour[probe, face, row, column] & wp.uint32((1 << 25) - 1)
  glow = whiteness(_unpack(packed, to_linear), whites[spot])
  away = wp.float32(distance[probe, face, row, column])
  if glow > 0.0 and away > 0.0:
    point = position[probe] + away * towards[face, row, column]
    out = wp.normalize(point - position[spot * PROBES])
    rows = lamps.shape[1]
    down = wp.acos(wp.clamp(out[2], -1.0, 1.0)) / wp.pi * wp.float32(rows)
    left = (wp.pi - wp.atan2(out[1], out[0])) / wp.pi * wp.float32(rows)
    y, x = wp.int32(wp.floor(down)), wp.int32(wp.floor(left))
    # The map is coarser, so the pixels on a lamp's rim may land just beside it.
    beside = wp.bool(False)
    for k in range(9):
      i = wp.clamp(y + k // 3 - 1, 0, rows - 1)
      beside = beside or lamps[spot, i, (x + k % 3 - 1 + 2 * rows) % (2 * rows)]
    if beside:
      packed |= wp.uint32(127.0 * glow + 0.5) << wp.uint32(25)
  colour[probe, face, row, column] = packed


@wp.func
def _is_rim(images: Panoramas, probe: wp.int32, direction: wp.vec3) -> wp.bool:
  n = images.colour.shape[2]
  pixel = face_pixel(direction, n)
  column = wp.clamp(wp.int32(wp.round(pixel[1])), 0, n - 1)
  row = wp.clamp(wp.int32(wp.round(pixel[2])), 0, n - 1)
  packed = images.colour[probe, wp.int32(pixel[0]), row, column]
  return ((packed >> wp.uint32(24)) & wp.uint32(1)) != wp.uint32(0)


@wp.func
def _surface_colour(
  images: Panoramas, probe: wp.int32, point: wp.vec3, peak: wp.float32
) -> wp.vec3:
  """Colour of the surface at a point that the panorama sees, relative to its centre.

  Of the four pixels around it, only those that show this surface count. Otherwise the rims
  of near things would leave an outline on what is behind them.
  """
  n = images.colour.shape[2]
  pixel, away = face_pixel(point, n), wp.length(point)
  face = wp.int32(pixel[0])
  left = wp.clamp(wp.int32(wp.floor(pixel[1])), 0, n - 2)
  top = wp.clamp(wp.int32(wp.floor(pixel[2])), 0, n - 2)
  u, v = pixel[1] - wp.float32(left), pixel[2] - wp.float32(top)
  colour, total = wp.vec3(0.0), wp.float32(0.0)
  for k in range(4):
    row, column = top + k // 2, left + k % 2
    share = wp.where(k % 2 == 1, u, 1.0 - u) * wp.where(k // 2 == 1, v, 1.0 - v)
    if (
      wp.abs(wp.float32(images.distance[probe, face, row, column]) - away) < 0.05 * away
    ):
      colour += share * _light(images, probe, face, row, column, peak)
      total += share
  if total < 0.05:
    return _colour_at(images, probe, point, peak)
  return colour / total


@wp.func
def _is_surface(
  images: Panoramas, spot: wp.int32, probe: wp.int32, point: wp.vec3
) -> wp.bool:
  """Whether a panorama sees a surface at a point, and no two others see through it."""
  out = point - images.position[probe]
  away = wp.length(out)
  if wp.abs(_distance_at(images, probe, out) - away) >= 0.01 * away:
    return False
  through = wp.int32(0)
  for i in range(PROBES):
    out = point - images.position[spot * PROBES + i]
    # Right beside something nearer it may have missed the point by a pixel.
    if _scanned_at(images, spot * PROBES + i, out) > 1.03 * wp.length(out):
      if not _is_rim(images, spot * PROBES + i, out):
        through += 1
  return through < 2


@wp.func
def surface_normal(
  images: Panoramas, spot: wp.int32, point: wp.vec3, floor: wp.float32
) -> wp.vec3:
  """Which way the scanned surface at a point faces.

  From the points around it in the panorama that sees it best, far enough apart for the
  bumps of the scan not to matter.
  """
  up = wp.vec3(0.0, 0.0, 1.0)
  if wp.abs(point[2] - floor) < 0.05:
    return up
  best, least = spot * PROBES, wp.float32(NOWHERE)
  for i in range(PROBES):
    out = point - images.position[spot * PROBES + i]
    miss = wp.abs(_distance_at(images, spot * PROBES + i, out) - wp.length(out))
    if miss < least:
      best, least = spot * PROBES + i, miss
  centre = images.position[best]
  ahead = wp.normalize(point - centre)
  right = wp.normalize(
    wp.cross(ahead, wp.where(wp.abs(ahead[2]) < 0.9, up, wp.vec3(1.0, 0.0, 0.0)))
  )
  above = wp.cross(right, ahead)
  here = ahead * _distance_at(images, best, ahead)
  across = _step(images, best, ahead, right, here)
  along = _step(images, best, ahead, above, here)
  normal = wp.normalize(wp.cross(across, along))
  return wp.where(wp.dot(normal, ahead) > 0.0, -normal, normal)


@wp.func
def _step(
  images: Panoramas,
  probe: wp.int32,
  ahead: wp.vec3,
  aside: wp.vec3,
  here: wp.vec3,
) -> wp.vec3:
  """Along the surface from one side to the other, or where there is an edge, up to it."""
  one, other = wp.normalize(ahead + 0.04 * aside), wp.normalize(ahead - 0.04 * aside)
  forth = one * _distance_at(images, probe, one) - here
  back = here - other * _distance_at(images, probe, other)
  long, short = wp.length(forth), wp.length(back)
  if wp.max(long, short) < 1.5 * wp.min(long, short):
    return forth + back
  return wp.where(long < short, forth, back)


@wp.func
def _hit(
  images: Panoramas,
  spot: wp.int32,
  probe: wp.int32,
  camera: wp.vec3,
  direction: wp.vec3,
) -> wp.float32:
  """How far a ray goes until it meets a surface that the panorama sees, or -1.

  Seen from the panorama, the points of the ray lie on an arc. We walk along it, in steps of
  four pixels, until the ray dives under what is seen there. That is either its surface or,
  where the distance jumps, only its edge: then the ray passes behind it, and the walk goes
  on.
  """
  start = camera - images.position[probe]
  # Up to here the ray is closer to the panorama than anything it sees.
  along, nearest = wp.dot(start, direction), images.nearest[probe]
  reach = nearest * nearest - wp.length_sq(start) + along * along
  first = wp.max(0.1, wp.sqrt(wp.max(reach, 0.0)) - along)
  arc = wp.acos(
    wp.clamp(wp.dot(wp.normalize(start + direction * first), direction), -1.0, 1.0)
  )
  steps = 1 + wp.int32(arc * wp.float32(images.distance.shape[2]) / 8.0)

  before, clear = wp.float32(first), wp.bool(True)
  for k in range(steps):
    t = first / (1.0 - (wp.float32(k) + 0.999) / wp.float32(steps))
    point = start + direction * t
    free = _distance_at(images, probe, point) > wp.length(point)
    if clear and not free:
      low, high = wp.float32(before), wp.float32(t)
      for _ in range(5):
        middle = 2.0 * low * high / (low + high)
        point = start + direction * middle
        if _distance_at(images, probe, point) > wp.length(point):
          low = middle
        else:
          high = middle
      end = wp.float32(high)
      for _ in range(2):
        point = start + direction * end
        end += _distance_at(images, probe, point) - wp.length(point)
        end = wp.clamp(end, 0.97 * low, 1.03 * high)
      if _is_surface(images, spot, probe, camera + direction * end):
        return end
    clear, before = free, t
  return -1.0


@wp.func
def _settle_once(
  images: Panoramas,
  probe: wp.int32,
  start: wp.vec3,
  direction: wp.vec3,
  end: wp.float32,
) -> wp.float32:
  point = start + direction * end
  return wp.max(end + _distance_at(images, probe, point) - wp.length(point), 0.05)


@wp.func
def _settle(
  images: Panoramas,
  probe: wp.int32,
  start: wp.vec3,
  direction: wp.vec3,
  guess: wp.float32,
) -> wp.float32:
  """How far a ray goes until it meets what the panorama sees, close to a guess."""
  end = wp.float32(guess)
  for _ in range(2):  # more of them wander off to other surfaces
    end = _settle_once(images, probe, start, direction, end)
  return end


@wp.func
def _look(
  images: Panoramas,
  spot: wp.int32,
  camera: wp.vec3,
  direction: wp.vec3,
  guesses: wp.vec3,
  peak: wp.float32,
) -> wp.vec3:
  """Linear colour of the room along a ray, from the panoramas that see where it ends.

  Each panorama tries the guesses in turn, nearest first. The nearest surface found is where
  the ray ends, whichever panorama found it. If none did, the closest panorama has the best
  idea of what is there.
  """
  away = _PerProbe()
  end, least, closest = wp.float32(NOWHERE), wp.float32(NOWHERE), wp.int32(0)
  for i in range(PROBES):
    probe = spot * PROBES + i
    start = camera - images.position[probe]
    for g in range(3):
      if away[i] == 0.0 and guesses[g] < NOWHERE:
        t = _settle(images, probe, start, direction, guesses[g])
        if _is_surface(images, spot, probe, camera + direction * t):
          away[i] = t
          end = wp.min(end, t)
    aside = wp.length_sq(start)
    if aside < least:
      least, closest = aside, probe
  if end == NOWHERE:
    start = camera - images.position[closest]
    # Mostly at the rim of something, where the search flips between it and what is behind.
    t = _settle(images, closest, start, direction, _HOLE)
    t = wp.min(t, _settle_once(images, closest, start, direction, t))
    return _colour_at(images, closest, start + direction * t, peak)

  colour, total = wp.vec3(0.0), wp.float32(0.0)
  for i in range(PROBES):
    if away[i] > 0.0 and away[i] < 1.03 * end:
      start = camera - images.position[spot * PROBES + i]
      point = start + direction * away[i]
      weight = 1.0 / (wp.length_sq(start) + 1e-6)
      if _is_rim(images, spot * PROBES + i, point):
        weight *= 0.01  # another panorama may see it clean
      colour += weight * _surface_colour(images, spot * PROBES + i, point, peak)
      total += weight
  return colour / total


@wp.func
def srgb(light: wp.float32) -> wp.float32:
  """Linear light as sRGB, from 0 to 1."""
  x = wp.clamp(light, 0.0, 1.0)
  return wp.where(x <= 0.0031308, 12.92 * x, 1.055 * wp.pow(x, 1.0 / 2.4) - 0.055)


@wp.func
def _srgb8(light: wp.float32) -> wp.uint32:
  return wp.uint32(255.0 * srgb(light) + 0.5)


@wp.struct
class Cameras:
  """Every environment's camera and the room it is in."""

  spot_points: wp.array[wp.vec3]
  spot: wp.array[wp.int32]
  yaw: wp.array[wp.float32]
  origin: wp.array[wp.vec3]
  towards: wp.array[wp.vec3]
  position: wp.array[wp.vec3]
  rotation: wp.array[wp.mat33]
  fovy: wp.array[wp.float32]


@wp.func
def place_in_room(cameras: Cameras, i: wp.int32) -> wp.vec3:
  up = wp.vec3(0.0, 0.0, 1.0)
  into_room = wp.quat_from_axis_angle(up, cameras.yaw[i])
  offset = wp.quat_rotate(into_room, cameras.position[i] - cameras.origin[i])
  return cameras.spot_points[cameras.spot[i]] + offset


@wp.func
def ray_in_room(
  cameras: Cameras,
  i: wp.int32,
  column: wp.float32,
  row: wp.float32,
  width: wp.int32,
  height: wp.int32,
) -> wp.vec3:
  """Direction through a point of the image; the first pixel spans 0 to 1."""
  fovy = cameras.fovy[i % cameras.fovy.shape[0]]
  pixel = wp.tan(0.5 * wp.radians(fovy)) / (0.5 * wp.float32(height))
  x = (column - 0.5 * wp.float32(width)) * pixel
  y = (0.5 * wp.float32(height) - row) * pixel
  direction = wp.normalize(cameras.rotation[i] @ wp.vec3(x, y, -1.0))
  up = wp.vec3(0.0, 0.0, 1.0)
  return wp.quat_rotate(wp.quat_from_axis_angle(up, cameras.yaw[i]), direction)


@wp.kernel
def _find_ends(
  images: Panoramas,
  cameras: Cameras,
  coverage: wp.array3d[wp.float32],
  chosen: wp.array[wp.int32],
  ends: wp.array3d[wp.float32],
):
  """How far the room is from the camera at the centre of every pixel that shows it."""
  n, row, column = wp.tid()
  i = chosen[n]
  spot = cameras.spot[i]
  if spot < 0 or coverage[i, row, column] >= 1.0:
    return
  camera = place_in_room(cameras, i)
  x, y = wp.float32(column) + 0.5, wp.float32(row) + 0.5
  direction = ray_in_room(cameras, i, x, y, ends.shape[2], ends.shape[1])
  end = wp.float32(NOWHERE)
  for k in range(PROBES):
    away = _hit(images, spot, spot * PROBES + k, camera, direction)
    if away > 0.0:
      end = wp.min(end, away)
  ends[i, row, column] = end


@wp.func
def _room_light(
  images: Panoramas,
  cameras: Cameras,
  ends: wp.array3d[wp.float32],
  samples: wp.int32,
  peak: wp.float32,
  i: wp.int32,
  row: wp.int32,
  column: wp.int32,
) -> wp.vec3:
  """Mean light of the room over a pixel."""
  height, width = ends.shape[1], ends.shape[2]
  # A ray beside the centre may hit something that only a neighbour's centre hits.
  around = wp.float32(NOWHERE)
  for k in range(9):
    beside = wp.clamp(column + k % 3 - 1, 0, width - 1)
    around = wp.min(around, ends[i, wp.clamp(row + k // 3 - 1, 0, height - 1), beside])
  guesses = wp.vec3(around, ends[i, row, column], _HOLE)
  camera = place_in_room(cameras, i)
  room = wp.vec3(0.0)
  for k in range(samples * samples):
    x = wp.float32(column) + (wp.float32(k % samples) + 0.5) / wp.float32(samples)
    y = wp.float32(row) + (wp.float32(k // samples) + 0.5) / wp.float32(samples)
    direction = ray_in_room(cameras, i, x, y, width, height)
    room += _look(images, cameras.spot[i], camera, direction, guesses, peak)
  return room / wp.float32(samples * samples)


@wp.kernel
def _draw_room(
  images: Panoramas,
  cameras: Cameras,
  linear: wp.array3d[wp.vec3],
  coverage: wp.array3d[wp.float32],
  chosen: wp.array[wp.int32],
  ends: wp.array3d[wp.float32],
  samples: wp.int32,
  peak: wp.float32,
  out: wp.array3d[wp.vec3h],
):
  n, row, column = wp.tid()
  i = chosen[n]
  light = wp.vec3(linear[i, row, column])
  covered = coverage[i, row, column]
  if covered < 1.0 and cameras.spot[i] >= 0:
    room = _room_light(images, cameras, ends, samples, peak, i, row, column)
    light += (1.0 - covered) * room
  out[i, row, column] = wp.vec3h(light)


@wp.func
def _height_over(
  cameras: Cameras,
  distance: wp.array3d[wp.float32],
  normal: wp.vec3,
  i: wp.int32,
  row: wp.int32,
  column: wp.int32,
) -> wp.float32:
  """How far along a normal the point is that a pixel shows, from the camera."""
  x, y = wp.float32(column) + 0.5, wp.float32(row) + 0.5
  ray = ray_in_room(cameras, i, x, y, distance.shape[2], distance.shape[1])
  return distance[i, row, column] * wp.dot(normal, ray)


@wp.func
def _shade_at(
  shade: wp.array3d[wp.uint32],
  cameras: Cameras,
  distance: wp.array3d[wp.float32],
  normal: wp.vec3,
  what: wp.int32,
  i: wp.int32,
  row: wp.int32,
  column: wp.int32,
) -> wp.vec3:
  """The shade on one of the surfaces of a pixel: see `SceneShadows.shade`.

  The mean over the pixels around it that show the same surface. Their rays cover all
  directions in turn, in squares of 4 pixels. The same surface is what lies in its plane, or
  at its distance where the normal (in the room) is not known, and is zero.
  """
  here = distance[i, row, column]
  flat = wp.length_sq(normal) > 0.0 and wp.isfinite(here)
  height = wp.float32(0.0)
  if flat:
    height = _height_over(cameras, distance, normal, i, row, column)
  total, weights = wp.vec3(0.0), wp.float32(0.0)
  for k in range(25):
    down, across = k // 5 - 2, k % 5 - 2
    y, x = row + down, column + across
    if y < 0 or x < 0 or y >= shade.shape[1] or x >= shade.shape[2]:
      continue
    packed = shade[i, y, x]
    if wp.int32(packed >> wp.uint32(24)) != what:
      continue
    if flat:
      other = _height_over(cameras, distance, normal, i, y, x)
      if wp.abs(other - height) > 0.02:
        continue
    elif here < NOWHERE and wp.abs(distance[i, y, x] - here) > 0.04 * here:
      continue
    weight = wp.where(wp.abs(down) == 2, 0.5, 1.0) * wp.where(
      wp.abs(across) == 2, 0.5, 1.0
    )
    total += weight * wp.vec3(
      wp.float32(packed & wp.uint32(255)),
      wp.float32((packed >> wp.uint32(8)) & wp.uint32(255)),
      wp.float32((packed >> wp.uint32(16)) & wp.uint32(255)),
    )
    weights += weight
  if weights == 0.0:
    return wp.vec3(1.0, 0.0, 0.0)
  mean = total / (255.0 * weights)
  # What blocks light has some of its own to give.
  around = mean[0] / (1.0 - _BOUNCE * (1.0 - mean[0]))
  return wp.vec3(around, mean[1], mean[2])


@wp.kernel
def _draw_shaded_room(
  images: Panoramas,
  cameras: Cameras,
  linear: wp.array3d[wp.vec3],
  coverage: wp.array3d[wp.float32],
  chosen: wp.array[wp.int32],
  ends: wp.array3d[wp.float32],
  samples: wp.int32,
  peak: wp.float32,
  shade: wp.array3d[wp.uint32],
  lights: RoomLights,
  distance: wp.array3d[wp.float32],
  indirect: wp.array3d[wp.vec3h],
  normal: wp.array3d[wp.vec3h],
  out: wp.array3d[wp.vec3h],
):
  n, row, column = wp.tid()
  i = chosen[n]
  light = wp.vec3(linear[i, row, column])
  covered = coverage[i, row, column]
  spot = cameras.spot[i]
  if covered > 0.0 and spot >= 0:
    into_room = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), cameras.yaw[i])
    faces = wp.quat_rotate(into_room, wp.vec3(normal[i, row, column]))
    arrives = _shade_at(shade, cameras, distance, faces, 1, i, row, column)[0]
    lost = (1.0 - arrives) * covered * wp.vec3(indirect[i, row, column])
    light = wp.max(light - lost, arrives * light)
  if covered < 1.0 and spot >= 0:
    room = _room_light(images, cameras, ends, samples, peak, i, row, column)
    found = _shade_at(shade, cameras, ends, wp.vec3(0.0), 2, i, row, column)
    rest, main = lights.rest[spot], lights.main[spot]
    for k in range(3):
      whole_light = rest[k] + found[2] * main[k]
      arriving = found[0] * rest[k] + found[1] * main[k]
      room[k] = room[k] * wp.min(arriving / wp.max(whole_light, 1e-6), 1.0)
    light += (1.0 - covered) * room
  out[i, row, column] = wp.vec3h(light)


@wp.kernel
def _pack_srgb(
  linear: wp.array3d[wp.vec3h],
  chosen: wp.array[wp.int32],
  out: wp.array3d[wp.uint32],
):
  n, row, column = wp.tid()
  i = chosen[n]
  light = wp.vec3(linear[i, row, column])
  out[i, row, column] = (
    _srgb8(light[0])
    | (_srgb8(light[1]) << wp.uint32(8))
    | (_srgb8(light[2]) << wp.uint32(16))
    | (wp.uint32(255) << wp.uint32(24))
  )


@wp.kernel
def _unroll(
  images: Panoramas,
  probe: wp.int32,
  peak: wp.float32,
  light: wp.array2d[wp.vec4],
):
  """A panorama as a map: the top row looks up, the centre column along +x, +y to its left.

  The fourth channel is how much of the pixel the scan covers; the colour is multiplied by
  it.
  """
  row, column = wp.tid()
  height = wp.float32(light.shape[0])
  total = wp.vec4(0.0)
  for i in range(4):
    for j in range(4):
      down = (wp.float32(row) + (wp.float32(i) + 0.5) / 4.0) / height * wp.pi
      left = wp.pi - (wp.float32(column) + (wp.float32(j) + 0.5) / 4.0) / height * wp.pi
      across = wp.sin(down)
      direction = wp.vec3(across * wp.cos(left), across * wp.sin(left), wp.cos(down))
      if _scanned_at(images, probe, direction) > 0.0:
        colour = _colour_at(images, probe, direction, peak)
        total += wp.vec4(colour[0], colour[1], colour[2], 1.0)
  light[row, column] = total / 16.0
