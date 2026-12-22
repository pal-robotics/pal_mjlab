"""The simulated part of an image: robot, table and objects, lit by the room they are in."""

import copy
from typing import Protocol

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import raywarp as rw
import raywarp.integrations.mujoco as rw_mujoco
import torch
import warp as wp

from pal_mjlab.photoreal.camera_mount import CameraMount

_HIDDEN_GROUP = 5


class Foreground(Protocol):
  """Draws one camera of every environment. Arrays are (num_envs, height, width)."""

  linear: wp.array
  """vec3, linear light, already multiplied by the coverage."""
  coverage: wp.array
  """float32, how much of the pixel is covered, 0 to 1."""
  distance: wp.array
  """float32, metres along the ray through the pixel's centre, inf where it hits nothing."""

  def set_environment(
    self, env_ids: torch.Tensor, index: torch.Tensor, yaw: torch.Tensor
  ) -> None:
    """Light these environments with one of the maps, turned about the vertical (radians)."""
    ...

  def draw(self, active: wp.array) -> None:
    """Draw the environments whose entry (int32) is not 0; the others keep their image."""
    ...


@wp.kernel
def _list_active(active: wp.array[wp.int32], ids: wp.array[wp.int32]):
  i = wp.tid()
  ids[i] = wp.where(active[i] != 0, i, -1)


@wp.kernel
def _read_coverage(rgba: wp.array3d[wp.vec4ub], coverage: wp.array3d[wp.float32]):
  i, y, x = wp.tid()
  coverage[i, y, x] = wp.float32(rgba[i, y, x][3]) / 255.0


@wp.kernel
def _rotation_matrices(quats: wp.array2d[wp.quat], matrices: wp.array2d[wp.mat33]):
  i, geom = wp.tid()
  q = quats[i, geom]  # MuJoCo's order: w first
  matrices[i, geom] = wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))


class _DataWithMatrices:
  """MuJoCo 4.2's data with `geom_xmat`, which it no longer has and raywarp 0.4.0 reads."""

  def __init__(self, data: mjwarp.Data) -> None:
    self._data = data
    shape, device = data.geom_xquat.shape, data.geom_xquat.device
    self.geom_xmat = wp.zeros(shape, dtype=wp.mat33, device=device)
    self.update()

  def __getattr__(self, name: str):
    return getattr(self._data, name)

  def update(self) -> None:
    quats = self._data.geom_xquat
    wp.launch(
      _rotation_matrices, quats.shape, [quats], [self.geom_xmat], device=quats.device
    )


def _without_ground(mj_model: mujoco.MjModel) -> mujoco.MjModel:
  """The model with mjlab's terrain in a group that is not drawn: the room has a floor."""
  terrain = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
  shown = copy.copy(mj_model)
  shown.geom_group[shown.geom_bodyid == terrain] = _HIDDEN_GROUP
  return shown


def _furniture(mj_model: mujoco.MjModel) -> list[int]:
  """Geoms on mocap bodies, where mjlab puts whatever has no joints."""
  root = mj_model.body_rootid[mj_model.geom_bodyid]
  return np.flatnonzero(mj_model.body_mocapid[root] >= 0).tolist()


class RaywarpForeground:
  """A `Foreground` drawn by raywarp.

  Environments are equirectangular maps, (h, 2h, 3) linear radiance: the top row looks up, the
  centre column along +x, and +y is a quarter of the width to its left.

  A pixel is the mean of `samples` x `samples` rays: 2 gives soft edges, 1 is almost four
  times faster.
  """

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    mount: CameraMount,
    environments: list[np.ndarray],
    samples: int = 2,
  ) -> None:
    lighting = rw.Lighting(
      envmap=[e.astype(np.float32) for e in environments],
      envmap_intensity=1.0,
      replace=True,  # the room is the only light, not MuJoCo's headlight
    )
    self._data = _DataWithMatrices(data)
    scene = rw_mujoco.scene(
      _without_ground(mj_model),
      model,
      self._data,
      adapter=rw_mujoco.Options(geom_groups=(0, 1, 2), use_skybox=False),
      lighting=lighting,
    )
    outputs = rw.Outputs(
      rgb=rw.settings.ColorOutput(alpha=True),
      hdr=rw.settings.FloatOutput(),
      depth=rw.settings.DepthOutput(convention="radial", miss="inf"),
    )
    settings = rw.RenderSettings().replace(rw.FAST)
    settings = settings.replace(
      {
        "outputs": outputs,
        "aa.spp": samples,
        "environment.background": False,
        "exposure.mode": "manual",
        # Bounced light inside the simulated scene. The room's own is in its map.
        "gi.enabled": False,
      }
    )
    self._renderer = rw.Renderer(
      scene,
      nworld=data.nworld,
      cameras=mount.name,
      resolution=(mount.width, mount.height),
      settings=settings,
      # Unless it is told, raywarp keeps furniture where it was first, without an error.
      per_world=rw.PerWorld(env=["id", "yaw"], pose=_furniture(mj_model)),
    )
    shape = (data.nworld, mount.height, mount.width)
    images = self._renderer.outputs
    self._rgba = images.rgb.reshape(shape)
    self.linear = images.hdr.reshape(shape)
    self.distance = images.depth.reshape(shape)
    self.coverage = wp.zeros(shape, dtype=wp.float32, device=self._rgba.device)
    self._ids = wp.zeros(data.nworld, dtype=wp.int32, device=self._rgba.device)
    self._index = wp.to_torch(self._renderer.per_world["env.id"]).flatten()
    self._yaw = wp.to_torch(self._renderer.per_world["env.yaw"]).flatten()

  def set_environment(
    self, env_ids: torch.Tensor, index: torch.Tensor, yaw: torch.Tensor
  ) -> None:
    self._index[env_ids] = index.to(self._index.dtype)
    self._yaw[env_ids] = yaw.to(self._yaw.dtype)

  def draw(self, active: wp.array) -> None:
    device = self._ids.device
    wp.launch(_list_active, self._ids.shape, [active], [self._ids], device=device)
    self._data.update()
    self._renderer.render(self._data, active=self._ids)
    wp.launch(
      _read_coverage, self._rgba.shape, [self._rgba], [self.coverage], device=device
    )
