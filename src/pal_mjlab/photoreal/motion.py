"""How fast everything moves across the image."""

from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import warp as wp

from pal_mjlab.photoreal.room import Cameras

if TYPE_CHECKING:
  from pal_mjlab.photoreal.foreground import Foreground


class PixelMotion:
  """The velocity of what each pixel shows, from the velocities of MuJoCo's bodies.

  Unlike the difference between two images it needs no memory, so that a robot that a reset
  puts somewhere else has not moved.
  """

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    camera_id: int,
    height: int,
    width: int,
  ) -> None:
    self._model, self._data = model, data
    self._camera_body = int(mj_model.cam_bodyid[camera_id])
    shape = (data.nworld, height, width)
    self.velocity = wp.zeros(shape, dtype=wp.vec2h, device=data.cvel.device)

  def measure(
    self, cameras: Cameras, foreground: "Foreground", ends: wp.array, chosen: wp.array
  ) -> wp.array:
    """vec2h (num_envs, height, width), pixels per second to the right and down.

    `chosen`, int32 (k,), are the environments to measure; the others keep what they had.
    `ends` is how far the room is at every pixel, as `draw_room` returns it.
    """
    bodies = _Bodies()
    bodies.of_geom, bodies.root = self._model.geom_bodyid, self._model.body_rootid
    bodies.velocity, bodies.centre = self._data.cvel, self._data.subtree_com
    shown = [foreground.coverage, foreground.distance, foreground.geom, ends]
    inputs = [cameras, bodies, self._camera_body, *shown, chosen]
    out = self.velocity
    size = (len(chosen), *out.shape[1:])
    wp.launch(_measure_motion, size, inputs, [out], device=out.device)
    return out


@wp.struct
class _Bodies:
  of_geom: wp.array[wp.int32]
  root: wp.array[wp.int32]
  velocity: wp.array2d[wp.spatial_vector]
  """Angular first, linear at the centre of mass of the whole tree."""
  centre: wp.array2d[wp.vec3]


@wp.func
def _velocity_at(
  bodies: _Bodies, i: wp.int32, body: wp.int32, point: wp.vec3
) -> wp.vec3:
  """The velocity of the point of a body that is there now."""
  turning = wp.spatial_top(bodies.velocity[i, body])
  arm = point - bodies.centre[i, bodies.root[body]]
  return wp.spatial_bottom(bodies.velocity[i, body]) + wp.cross(turning, arm)


@wp.kernel
def _measure_motion(
  cameras: Cameras,
  bodies: _Bodies,
  camera_body: wp.int32,
  coverage: wp.array3d[wp.float32],
  distance: wp.array3d[wp.float32],
  geom: wp.array3d[wp.int32],
  ends: wp.array3d[wp.float32],
  chosen: wp.array[wp.int32],
  velocity: wp.array3d[wp.vec2h],
):
  k, row, column = wp.tid()
  i = chosen[k]
  height, width = coverage.shape[1], coverage.shape[2]
  fovy = cameras.fovy[i % cameras.fovy.shape[0]]
  focal = 0.5 * wp.float32(height) / wp.tan(0.5 * wp.radians(fovy))
  x = (wp.float32(column) + 0.5 - 0.5 * wp.float32(width)) / focal
  y = (0.5 * wp.float32(height) - wp.float32(row) - 0.5) / focal
  ray = wp.normalize(wp.vec3(x, y, -1.0))
  shown = geom[i, row, column]
  simulated = shown >= 0 and coverage[i, row, column] > 0.5
  away = wp.where(simulated, distance[i, row, column], ends[i, row, column])
  point = cameras.position[i] + away * (cameras.rotation[i] @ ray)

  moves = -_velocity_at(bodies, i, camera_body, point)
  if simulated:
    moves += _velocity_at(bodies, i, bodies.of_geom[shown], point)
  moves = wp.transpose(cameras.rotation[i]) @ moves
  depth = -away * ray[2]
  right = focal * (moves[0] + x * moves[2]) / depth
  down = -focal * (moves[1] + y * moves[2]) / depth
  velocity[i, row, column] = wp.vec2h(wp.vec2(right, down))
