"""The simulated part of an image: robot, table and objects, lit by the room they are in."""

from typing import Protocol

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import raywarp as rw
import raywarp.integrations.mujoco as rw_mujoco
import torch
import warp as wp

from pal_mjlab.photoreal.camera_mount import MAIN_LIGHT, CameraMount
from pal_mjlab.photoreal.light import MainLight
from pal_mjlab.photoreal.shadows import without_ground

_NEAREST = 0.02
"""Metres from the camera to the nearest thing that it shows, whatever is in the scene."""


class Foreground(Protocol):
  """Draws one camera of every environment. Arrays are (num_envs, height, width)."""

  linear: wp.array
  """vec3, linear light, already multiplied by the coverage."""
  coverage: wp.array
  """float32, how much of the pixel is covered, 0 to 1."""
  distance: wp.array
  """float32, metres along the ray through the pixel's centre, inf where it hits nothing."""
  indirect: wp.array
  """vec3h, the part of the light at the pixel's centre that is not from the main light."""
  normal: wp.array
  """vec3h, which way the surface there faces, in the world."""
  geom: wp.array
  """int32, the geom there, -1 for none."""

  def set_environment(
    self,
    env_ids: torch.Tensor,
    index: torch.Tensor,
    yaw: torch.Tensor,
    strength: torch.Tensor,
    towards: torch.Tensor | None = None,
  ) -> None:
    """Light these environments with one of the lights, turned about the vertical (radians).

    `strength` multiplies the main light; 1 leaves it as it was found. `towards`
    (len(env_ids), 3) is where it is before the turn, if that is somewhere else.
    """
    ...

  def set_materials(
    self,
    env_ids: torch.Tensor,
    changed: torch.Tensor,
    like: torch.Tensor,
    tint: torch.Tensor | None = None,
  ) -> None:
    """Make materials of the model look like others in these environments.

    `changed` are (m,) numbers of materials, `like` (len(env_ids), m), none see-through.
    `tint` (len(env_ids), m, 3) multiplies their colours.
    """
    ...

  def draw(self, chosen: wp.array) -> None:
    """Draw these environments, int32 (k,); the others keep their image."""
    ...

  def close(self) -> None:
    """Give the GPU's memory back."""
    ...


@wp.kernel
def _read_coverage(
  rgba: wp.array3d[wp.vec4ub],
  chosen: wp.array[wp.int32],
  coverage: wp.array3d[wp.float32],
):
  k, y, x = wp.tid()
  i = chosen[k]
  coverage[i, y, x] = wp.float32(rgba[i, y, x][3]) / 255.0


@wp.kernel
def _rotation_matrices(quats: wp.array2d[wp.quat], matrices: wp.array2d[wp.mat33]):
  i, geom = wp.tid()
  q = quats[i, geom]  # MuJoCo's order: w first
  matrices[i, geom] = wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))


class _ShownData:
  """MuJoCo's data as raywarp 0.4.0 wants it.

  It has `geom_xmat`, which MuJoCo 4.2 dropped, and lights of its own, so that the main light
  can come from a different side in every environment.
  """

  def __init__(self, data: mjwarp.Data) -> None:
    self._data = data
    shape, device = data.geom_xquat.shape, data.geom_xquat.device
    self.geom_xmat = wp.zeros(shape, dtype=wp.mat33, device=device)
    self.light_xdir = wp.clone(data.light_xdir)
    self.update()

  def __getattr__(self, name: str):
    return getattr(self._data, name)

  def update(self) -> None:
    quats = self._data.geom_xquat
    wp.launch(
      _rotation_matrices, quats.shape, [quats], [self.geom_xmat], device=quats.device
    )


class _ShownModel:
  """MuJoCo's model, with materials that can look different in every environment.

  raywarp loads the textures that it finds in these tables while the scene is built, so until
  `ready` each material goes through the looks of all others, one per row. See-through ones are
  left out: once raywarp finds any, it draws everything a third slower.
  """

  LOOKS = ("mat_texid", "mat_rgba", "mat_texrepeat", "mat_texuniform")

  def __init__(
    self, mj_model: mujoco.MjModel, model: mjwarp.Model, nworld: int
  ) -> None:
    self._model = model
    solid = np.flatnonzero(mj_model.mat_rgba[:, 3] == 1)
    rows = np.arange(max(nworld, len(solid)))[:, None]
    self._own = {}
    for name in self.LOOKS:
      looks, like = getattr(mj_model, name), getattr(model, name)
      self._own[name] = np.broadcast_to(looks, (len(rows), *looks.shape))
      turned = self._own[name].copy()
      turned[:, solid] = looks[solid[(np.arange(len(solid)) + rows) % len(solid)]]
      setattr(self, name, wp.array(turned, dtype=like.dtype, device=like.device))

  def __getattr__(self, name: str):
    return getattr(self._model, name)

  def ready(self) -> None:
    for name, looks in self._own.items():
      getattr(self, name).assign(looks)


def _furniture(mj_model: mujoco.MjModel) -> list[int]:
  """Geoms on mocap bodies, where mjlab puts whatever has no joints."""
  root = mj_model.body_rootid[mj_model.geom_bodyid]
  return np.flatnonzero(mj_model.body_mocapid[root] >= 0).tolist()


class RaywarpForeground:
  """A `Foreground` drawn by raywarp.

  Lights are an equirectangular map each, (h, 2h, 3) linear radiance, and the main light, which
  the map leaves out. The map's top row looks up, its centre column along +x, and +y is a
  quarter of the width to its left.

  A pixel is the mean of `samples` x `samples` rays: 2 gives soft edges, 1 is almost four
  times faster.
  """

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    mount: CameraMount,
    lights: list[tuple[np.ndarray, MainLight | None]],
    samples: int = 2,
  ) -> None:
    lighting = rw.Lighting(
      envmap=[light_map.astype(np.float32) for light_map, _ in lights],
      envmap_intensity=1.0,
      replace=True,  # the room is the only light, not MuJoCo's headlight
    )
    self._data = _ShownData(data)
    self._model = _ShownModel(mj_model, model, data.nworld)
    shown = without_ground(mj_model)
    # raywarp clips where MuJoCo does, which is further away the larger the scene is.
    shown.vis.map.znear = _NEAREST / shown.stat.extent
    scene = rw_mujoco.scene(
      shown,
      self._model,
      self._data,
      adapter=rw_mujoco.Options(geom_groups=(0, 1, 2), use_skybox=False),
      lighting=lighting,
    )
    outputs = rw.Outputs(
      rgb=rw.settings.ColorOutput(alpha=True),
      hdr=rw.settings.FloatOutput(),
      depth=rw.settings.DepthOutput(convention="radial", miss="inf"),
      indirect=rw.settings.FloatOutput(dtype="float16"),
      normal=rw.settings.NormalOutput(frame="geometric", dtype="float16"),
      seg=rw.settings.IdOutput(),
    )
    settings = rw.RenderSettings().replace(rw.FAST)
    settings = settings.replace(
      {
        "outputs": outputs,
        "aa.spp": samples,
        "environment.background": False,
        "exposure.mode": "manual",
        # 1 is white. By its own scale all our light is so dim that it casts no shadows.
        "exposure.ev100": 0.0,
        # Windows are wide, so their shadows are soft.
        "shadows.samples": 4,  # for each of the pixel's rays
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
      per_world=rw.PerWorld(
        env=["id", "yaw"],
        light=["color", "strength", "radius"],
        material=["specular_roughness", "base_metalness"],
        pose=_furniture(mj_model),
      ),
    )
    self._model.ready()
    tables = [getattr(self._model, name) for name in _ShownModel.LOOKS]
    fields = ("specular_roughness", "base_metalness")
    tables += [self._renderer.per_world[f"material.{name}"] for name in fields]
    # Each table, and the model's own looks to choose from.
    self._looks = [(own := wp.to_torch(table), own[0].clone()) for table in tables]
    shape = (data.nworld, mount.height, mount.width)
    images = self._renderer.outputs
    self._rgba = images.rgb.reshape(shape)
    self.linear = images.hdr.reshape(shape)
    self.distance = images.depth.reshape(shape)
    self.indirect = images.indirect.reshape(shape)
    self.normal = images.normal.reshape(shape)
    self.geom = images.seg.reshape(shape)
    self.coverage = wp.zeros(shape, dtype=wp.float32, device=self._rgba.device)
    self._ids = wp.zeros(data.nworld, dtype=wp.int32, device=self._rgba.device)
    self._few_ids = self._ids[: max(data.nworld // 3, 1)]
    self._index = wp.to_torch(self._renderer.per_world["env.id"]).flatten()
    self._yaw = wp.to_torch(self._renderer.per_world["env.yaw"]).flatten()
    self._set_up_main_light(mj_model.light(MAIN_LIGHT).id, [m for _, m in lights])

  def _set_up_main_light(self, light: int, found: list[MainLight | None]) -> None:
    def of(name: str) -> torch.Tensor:
      return wp.to_torch(self._renderer.per_world[f"light.{name}"])[:, light]

    self._light_colour, self._light_radius = of("color"), of("radius")
    self._light_strength = of("strength")
    self._light_travels = wp.to_torch(self._data.light_xdir)[:, light]
    none = MainLight(np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.0)
    table = [light or none for light in found]

    def column(values: list) -> torch.Tensor:
      device = self._light_colour.device
      return torch.tensor(np.array(values), dtype=torch.float32, device=device)

    self._towards = column([light.direction for light in table])
    self._colours = column([light.colour for light in table])
    self._radii = column([np.radians(light.angle / 2) for light in table])
    everyone = torch.arange(len(self._index), device=self._index.device)
    self.set_environment(
      everyone, self._index.clone(), self._yaw.clone(), torch.ones_like(self._yaw)
    )

  def set_environment(
    self,
    env_ids: torch.Tensor,
    index: torch.Tensor,
    yaw: torch.Tensor,
    strength: torch.Tensor,
    towards: torch.Tensor | None = None,
  ) -> None:
    self._index[env_ids] = index.to(self._index.dtype)
    self._yaw[env_ids] = yaw.to(self._yaw.dtype)
    if towards is None:
      towards = self._towards[index.long()]
    x, y, z = towards.unbind(1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    # raywarp wants the way the light travels, not where it comes from.
    travels = -torch.stack([c * x - s * y, s * x + c * y, z], 1)
    self._light_travels[env_ids] = travels.to(torch.float32)
    self._light_colour[env_ids] = self._colours[index.long()]
    self._light_radius[env_ids] = self._radii[index.long()]
    self._light_strength[env_ids] = strength.to(torch.float32)

  def set_materials(
    self,
    env_ids: torch.Tensor,
    changed: torch.Tensor,
    like: torch.Tensor,
    tint: torch.Tensor | None = None,
  ) -> None:
    where = (env_ids[:, None], changed[None])
    for own, looks in self._looks:
      own[where] = looks[like]
    if tint is not None:
      colour = wp.to_torch(self._model.mat_rgba)
      colour[(*where, slice(3))] = (colour[(*where, slice(3))] * tint).clamp(max=1)

  def close(self) -> None:
    self._renderer.close()

  def draw(self, chosen: wp.array) -> None:
    device = self._ids.device
    # raywarp works on the whole list, holes too, and starts afresh for one of another length.
    # So there are two. Of robots that are not in step, a fifth is due at 10 Hz.
    ids = self._few_ids if len(chosen) <= len(self._few_ids) else self._ids
    ids.fill_(-1)
    wp.copy(ids, chosen, count=len(chosen))
    self._data.update()
    self._renderer.render(self._data, active=ids)
    size, inputs = (len(chosen), *self._rgba.shape[1:]), [self._rgba, chosen]
    wp.launch(_read_coverage, size, inputs, [self.coverage], device=device)
