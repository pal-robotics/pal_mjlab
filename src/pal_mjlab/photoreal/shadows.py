"""The shade that robot, table and objects leave on the scanned room and on each other."""

import copy

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from pal_mjlab.photoreal.room import (
  Cameras,
  Panoramas,
  RoomLights,
  RoomPool,
  place_in_room,
  ray_in_room,
  surface_normal,
)

HIDDEN_GROUP = 5
_CASTING_GROUPS = (0, 3)
"""Objects, and the collision shapes of the robot: 7 times faster than its meshes."""
_TILE = 4
"""Pixels in a square of this side share out the directions between them."""
_RAYS = 4
"""Per pixel, into the half space over a surface."""
_SLICES = 8
"""Images of all environments are done in this many parts, to save memory. Fewer environments
take fewer parts, down to one."""
_FARTHEST = 6.0
"""Metres from the camera. The robot's shade does not reach further."""
_REACH = 1.5
"""How far something shades the light from all around, metres."""
_LIGHT_REACH = 4.0
"""How long the shadows of the main light are, metres."""
_OFF = 0.005
"""Rays start this far off their surface, metres."""
_GOLDEN = 2.399963

FOREGROUND, ROOM = 1, 2


def without_ground(mj_model: mujoco.MjModel) -> mujoco.MjModel:
  """The model with mjlab's terrain in a group that is not drawn: the room has a floor."""
  terrain = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
  shown = copy.copy(mj_model)
  shown.geom_group[shown.geom_bodyid == terrain] = HIDDEN_GROUP
  return shown


class _Some:
  """MuJoCo Warp's model or data, with only some of the environments in these arrays.

  Its functions work on all environments. So they get one that has no others.
  """

  def __init__(
    self, whole, names: tuple[str, ...], num_envs: int, ids: torch.Tensor
  ) -> None:
    self._whole, self.nworld = whole, len(ids)
    for name in names:
      values = getattr(whole, name)
      if values.shape[0] == num_envs:
        some = wp.to_torch(values)[ids]
        values = wp.from_torch(some, dtype=values.dtype)
      setattr(self, name, values)

  def __getattr__(self, name: str):
    return getattr(self._whole, name)


_OF_MODEL = ("geom_size", "geom_rgba", "geom_matid", "geom_dataid", "mat_rgba")
_OF_DATA = ("geom_xpos", "geom_xquat")
"""What refitting the search tree and casting rays read of every environment."""


class SceneShadows:
  """How much light the simulated scene takes from each surface in an image."""

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    height: int,
    width: int,
  ) -> None:
    self._model, self._data = model, data
    num_envs, self._device = data.nworld, data.geom_xpos.device
    with wp.ScopedDevice(self._device):
      self._tree = mjwarp.create_render_context(
        without_ground(mj_model),
        nworld=num_envs,
        cam_res=(8, 8),
        render_rgb=False,
        render_depth=False,
        render_seg=False,
        use_textures=False,
        enabled_geom_groups=list(_CASTING_GROUPS),
        cam_active=[],
      )
    casts = np.isin(mj_model.geom_group, _CASTING_GROUPS)
    root = mj_model.body_rootid[mj_model.geom_bodyid]
    self._casts = wp.array(casts, dtype=wp.bool, device=self._device)
    self._root = wp.array(root, dtype=wp.int32, device=self._device)
    self.shade = wp.zeros(
      (num_envs, height, width), dtype=wp.uint32, device=self._device
    )
    """Per pixel, a byte each: the light from all around that arrives; the cosine towards the
    main light where it arrives; that cosine; and what the pixel shows."""

    if height % _SLICES:
      raise ValueError(f"images must be a multiple of {_SLICES} pixels high")
    # At least one whole image.
    self._most_rays = max(num_envs, _SLICES) * (height // _SLICES) * width

    def scratch(dtype) -> wp.array:
      return wp.zeros(self._most_rays, dtype=dtype, device=self._device)

    self._points, self._normals = scratch(wp.vec3), scratch(wp.vec3)
    self._shows, self._directions = scratch(wp.int32), scratch(wp.vec3)
    self._traced, self._away = scratch(wp.bool), scratch(wp.float32)
    self._geom, self._facing = scratch(wp.int32), scratch(wp.vec3)
    self._light, self._around = scratch(wp.vec2), scratch(wp.vec2)
    self._no_body = wp.full(height * width, -1, dtype=wp.int32, device=self._device)

  def cast(
    self,
    pool: RoomPool,
    cameras: Cameras,
    foreground,
    ends: wp.array,
    chosen: wp.array,
  ) -> wp.array:
    """Find the shade on every surface that the cameras see.

    Args:
      ends: how far the room is behind each pixel, as `draw_room` finds it.
      chosen: int32 (k,), the environments to do. The others keep their shade.
    """
    with wp.ScopedDevice(self._device):  # which mujoco_warp works on
      return self._cast(pool, cameras, foreground, ends, chosen)

  def _cast(self, pool, cameras, foreground, ends, chosen) -> wp.array:
    device, (num_envs, height, width) = self._device, self.shade.shape
    ids = wp.to_torch(chosen).long()
    # The chosen ones are the first in the search tree. Nobody looks at the rest of it.
    model = _Some(self._model, _OF_MODEL, num_envs, ids)
    data = _Some(self._data, _OF_DATA, num_envs, ids)
    mjwarp.refit_bvh(model, data, self._tree)
    everywhere = mjwarp._src.types.vec6f(-1, -1, -1, -1, -1, -1)
    # Few environments fit in one go: then there are fewer launches, and each has more to do.
    parts = 1
    while len(ids) * height * width > parts * self._most_rays:
      parts *= 2
    count = (len(ids), height // parts * width)

    def scratch(array: wp.array) -> wp.array:
      return array[: count[0] * count[1]].reshape(count)

    points, normals = scratch(self._points), scratch(self._normals)
    shows, directions = scratch(self._shows), scratch(self._directions)
    traced, away = scratch(self._traced), scratch(self._away)
    geom, facing = scratch(self._geom), scratch(self._facing)
    light, around = scratch(self._light), scratch(self._around)
    for part in range(parts):
      first = part * (height // parts)
      wp.launch(
        _find_surfaces,
        count,
        [
          pool.panoramas,
          cameras,
          foreground.coverage,
          foreground.distance,
          foreground.normal,
          foreground.geom,
          ends,
          chosen,
          first,
        ],
        [points, normals, shows, light, around],
        device=device,
      )
      for ray in range(1 + _RAYS):
        shown = [
          pool.light_table,
          cameras,
          chosen,
          normals,
          shows,
          first,
          width,
          ray,
        ]
        wp.launch(_aim, count, shown, [directions, traced], device=device)
        mjwarp.rays(
          model,
          data,
          points,
          directions,
          everywhere,
          True,
          self._no_body[: count[1]],
          away,
          geom,
          facing,
          self._tree,
          traced,
        )
        found = [directions, traced, away, geom, facing]
        wp.launch(
          _gather,
          count,
          [*shown[:5], *found, self._casts, self._root, ray],
          [light, around],
          device=device,
        )
      wp.launch(
        _store,
        count,
        [chosen, shows, light, around, first],
        [self.shade],
        device=device,
      )
    return self.shade


@wp.func
def _turn(cameras: Cameras, i: wp.int32) -> wp.quat:
  """From the world into the room."""
  return wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), cameras.yaw[i])


@wp.func
def _towards_light(lights: RoomLights, cameras: Cameras, i: wp.int32) -> wp.vec3:
  """Where the main light is, in the world."""
  towards = cameras.towards[i]
  if wp.length_sq(towards) == 0.0:
    towards = lights.towards[cameras.spot[i]]
  return wp.quat_rotate_inv(_turn(cameras, i), towards)


@wp.kernel
def _find_surfaces(
  images: Panoramas,
  cameras: Cameras,
  coverage: wp.array3d[wp.float32],
  distance: wp.array3d[wp.float32],
  normal: wp.array3d[wp.vec3h],
  geom: wp.array3d[wp.int32],
  ends: wp.array3d[wp.float32],
  chosen: wp.array[wp.int32],
  first: wp.int32,
  points: wp.array2d[wp.vec3],
  normals: wp.array2d[wp.vec3],
  shows: wp.array2d[wp.int32],
  light: wp.array2d[wp.vec2],
  around: wp.array2d[wp.vec2],
):
  """The point that each pixel shows, a little off its surface.

  `shows` is 0 for nothing, -1 for the room, and 1 more than the geom for the simulation.
  """
  n, ray = wp.tid()
  i = chosen[n]
  height, width = ends.shape[1], ends.shape[2]
  row, column = first + ray // width, ray % width
  shows[n, ray] = 0
  light[n, ray] = wp.vec2(0.0)
  around[n, ray] = wp.vec2(0.0)
  spot = cameras.spot[i]
  if spot < 0:
    return
  x, y = wp.float32(column) + 0.5, wp.float32(row) + 0.5
  direction = ray_in_room(cameras, i, x, y, width, height)
  turn, away, out = _turn(cameras, i), wp.float32(0.0), wp.vec3(0.0)
  if coverage[i, row, column] >= 0.5 and wp.isfinite(distance[i, row, column]):
    away = distance[i, row, column]
    out = wp.vec3(normal[i, row, column])
    shows[n, ray] = 1 + geom[i, row, column]
  elif ends[i, row, column] < _FARTHEST:
    away = ends[i, row, column]
    point = place_in_room(cameras, i) + direction * away
    floor = wp.vec3(cameras.spot_points[spot])
    out = wp.quat_rotate_inv(turn, surface_normal(images, spot, point, floor[2]))
    shows[n, ray] = -1
  else:
    return
  ahead = wp.quat_rotate_inv(turn, direction)
  points[n, ray] = cameras.position[i] + ahead * away + out * _OFF
  normals[n, ray] = out


@wp.func
def _place_in_tile(first: wp.int32, width: wp.int32, ray: wp.int32) -> wp.int32:
  """A number from 0 to 15, far from those of the pixels beside it."""
  x, y = (ray % width) % _TILE, (first + ray // width) % _TILE
  z = x ^ y
  return ((z & 1) << 3) | ((y & 1) << 2) | (z & 2) | ((y & 2) >> 1)


@wp.func
def _around_axis(axis: wp.vec3, x: wp.float32, y: wp.float32, z: wp.float32) -> wp.vec3:
  side = wp.where(wp.abs(axis[2]) < 0.9, wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0))
  right = wp.normalize(wp.cross(side, axis))
  return wp.normalize(right * x + wp.cross(axis, right) * y + axis * z)


@wp.kernel
def _aim(
  lights: RoomLights,
  cameras: Cameras,
  chosen: wp.array[wp.int32],
  normals: wp.array2d[wp.vec3],
  shows: wp.array2d[wp.int32],
  first: wp.int32,
  width: wp.int32,
  k: wp.int32,
  directions: wp.array2d[wp.vec3],
  traced: wp.array2d[wp.bool],
):
  """Ray 0 goes to the main light, the others anywhere over the surface.

  raywarp has already cast the main light's shadows on the simulation.
  """
  n, ray = wp.tid()
  i = chosen[n]
  traced[n, ray] = False
  if shows[n, ray] == 0 or (k == 0 and shows[n, ray] > 0):
    return
  place, normal = _place_in_tile(first, width, ray), normals[n, ray]
  if k == 0:
    spot = cameras.spot[i]
    if lights.angle[spot] <= 0.0:
      return
    towards = _towards_light(lights, cameras, i)
    share = (wp.float32(place) + 0.5) / wp.float32(_TILE * _TILE)
    out = wp.tan(0.5 * lights.angle[spot]) * wp.sqrt(share)
    turn = wp.float32(place) * _GOLDEN
    ahead = _around_axis(towards, out * wp.cos(turn), out * wp.sin(turn), 1.0)
    if wp.dot(ahead, normal) <= 0.0 or wp.dot(towards, normal) <= 0.0:
      return
  else:
    number = (k - 1) * _TILE * _TILE + place
    share = (wp.float32(number) + 0.5) / wp.float32(_RAYS * _TILE * _TILE)
    turn = wp.float32(number) * _GOLDEN
    out = wp.sqrt(share)  # so that each ray stands for as much light
    ahead = _around_axis(
      normal, out * wp.cos(turn), out * wp.sin(turn), wp.sqrt(1.0 - share)
    )
  directions[n, ray] = ahead
  traced[n, ray] = True


@wp.func
def _radiance(lights: RoomLights, spot: wp.int32, direction: wp.vec3) -> wp.float32:
  height = lights.radiance.shape[1]
  down = wp.acos(wp.clamp(direction[2], -1.0, 1.0)) / wp.pi
  left = (wp.pi - wp.atan2(direction[1], direction[0])) / wp.pi
  row = wp.clamp(wp.int32(down * wp.float32(height)), 0, height - 1)
  column = wp.clamp(wp.int32(left * wp.float32(height)), 0, 2 * height - 1)
  return lights.radiance[spot, row, column]


@wp.kernel
def _gather(
  lights: RoomLights,
  cameras: Cameras,
  chosen: wp.array[wp.int32],
  normals: wp.array2d[wp.vec3],
  shows: wp.array2d[wp.int32],
  directions: wp.array2d[wp.vec3],
  traced: wp.array2d[wp.bool],
  away: wp.array2d[wp.float32],
  geom: wp.array2d[wp.int32],
  facing: wp.array2d[wp.vec3],
  casts: wp.array[wp.bool],
  root: wp.array[wp.int32],
  k: wp.int32,
  light: wp.array2d[wp.vec2],
  around: wp.array2d[wp.vec2],
):
  n, ray = wp.tid()
  i = chosen[n]
  if not traced[n, ray]:
    return
  ahead, spot = directions[n, ray], cameras.spot[i]
  blocked = away[n, ray] >= 0.0 and wp.dot(facing[n, ray], ahead) < 0.0
  if blocked and shows[n, ray] > 0:
    # A robot's collision shapes wrap its meshes, which must not shade themselves.
    own = shows[n, ray] - 1
    if root[geom[n, ray]] == root[own] and not casts[own]:
      blocked = False
  if k == 0:
    towards = _towards_light(lights, cameras, i)
    cosine = wp.max(wp.dot(towards, normals[n, ray]), 0.0)
    lit = wp.where(blocked and away[n, ray] < _LIGHT_REACH, 0.0, cosine)
    light[n, ray] = wp.vec2(lit, cosine)
  else:
    comes = _radiance(lights, spot, wp.quat_rotate(_turn(cameras, i), ahead))
    passes = wp.float32(1.0)
    if blocked:
      passes = wp.smoothstep(0.5 * _REACH, _REACH, away[n, ray])
    around[n, ray] += comes * wp.vec2(passes, 1.0)


@wp.func
def _byte(x: wp.float32) -> wp.uint32:
  return wp.uint32(255.0 * wp.clamp(x, 0.0, 1.0) + 0.5)


@wp.kernel
def _store(
  chosen: wp.array[wp.int32],
  shows: wp.array2d[wp.int32],
  light: wp.array2d[wp.vec2],
  around: wp.array2d[wp.vec2],
  first: wp.int32,
  shade: wp.array3d[wp.uint32],
):
  n, ray = wp.tid()
  i = chosen[n]
  width = shade.shape[2]
  row, column = first + ray // width, ray % width
  what = wp.where(shows[n, ray] < 0, ROOM, FOREGROUND)
  if shows[n, ray] == 0:
    what = 0
  arrives = wp.float32(1.0)
  if around[n, ray][1] > 0.0:
    arrives = around[n, ray][0] / around[n, ray][1]
  shade[i, row, column] = (
    _byte(arrives)
    | (_byte(light[n, ray][0]) << wp.uint32(8))
    | (_byte(light[n, ray][1]) << wp.uint32(16))
    | (wp.uint32(what) << wp.uint32(24))
  )
