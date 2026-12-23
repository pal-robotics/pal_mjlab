"""Splats into panoramas of colour and distance, drawn once by mujoco_warp."""

from dataclasses import dataclass, replace

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import warp as wp

from pal_mjlab.photoreal.cubemap import (
  FACE_AXES,
  FACE_PIXELS,
  face_tangent,
  linear_to_srgb,
  srgb_to_linear,
)
from pal_mjlab.photoreal.splats import Splats

_VIEWS_AT_ONCE = 12
_FAINT = (0.4, 0.17, 0.07, 0.03)
"""Opacities that are enough for a distance where nothing on the ray is more solid.

The highest one that a ray reaches counts. They follow the renderer's 0.9 in even steps, so the
distance is that of the main thing on the ray, not of some haze in front of it.
"""
_SRGB_TO_LINEAR = srgb_to_linear(np.arange(256) / 255).astype(np.float32)


@dataclass(frozen=True)
class Probes:
  """Panoramas around one spot: k of them, each with the six faces of a cube."""

  position: np.ndarray
  """float32 (k, 3)."""
  rgb: np.ndarray
  """uint8 sRGB (k, 6, n, n, 3)."""
  distance: np.ndarray
  """float16 (k, 6, n, n), metres along the ray, 0 where the scan has a hole."""


def bake_probes(splats: Splats, positions: np.ndarray) -> Probes:
  count, n = len(positions), FACE_PIXELS
  rgb, distance = draw_splats(
    splats,
    np.repeat(positions, 6, 0),
    np.tile(FACE_AXES, (count, 1, 1)),
    2 * np.degrees(np.arctan(face_tangent(n))),
    n,
    n,
    samples=2,
  )
  return Probes(
    position=np.asarray(positions, np.float32),
    rgb=rgb.reshape(count, 6, n, n, 3),
    distance=distance.reshape(count, 6, n, n).astype(np.float16),
  )


def draw_splats(
  splats: Splats,
  positions: np.ndarray,
  rotations: np.ndarray,
  fovy: float,
  width: int,
  height: int,
  samples: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
  """Draw the splats themselves, slowly and well: what the panoramas are measured against.

  Args:
    positions: (k, 3) cameras.
    rotations: (k, 3, 3) camera to world; a camera looks along its -z, with y up.
    fovy: vertical field of view in degrees.
    samples: rays per pixel, along each side.

  Returns:
    uint8 sRGB (k, height, width, 3), and float32 metres along the ray (k, height, width),
    0 where there is nothing.
  """
  size = (width * samples, height * samples)
  mj_model = _camera_model(size, fovy)
  model = mjwarp.put_model(mj_model)
  data = mjwarp.make_data(mj_model, nworld=_VIEWS_AT_ONCE)

  solid = mjwarp.create_render_context(
    mj_model,
    nworld=_VIEWS_AT_ONCE,
    cam_res=size,
    render_rgb=True,
    render_depth=True,
    splat_position=splats.position,
    splat_rotation=splats.rotation,
    splat_scale=splats.scale,
    splat_rgba=splats.rgba,
  )
  # Trainers learn black surfaces as splats that are hardly there. They look right, but
  # only these see where they are. One for each opacity, because the renderer keeps the first
  # threshold that it has drawn with. They share the scan, its search tree and the images
  # with the first, which must not have drawn yet.
  faint = [
    replace(
      solid,
      render_rgb=wp.zeros(1, dtype=bool),
      any_rgb=False,
      splat_depth_transmittance_threshold=1 - opacity,
    )
    for opacity in _FAINT
  ]
  along_ray = _ray_lengths(size, fovy)

  images = []
  for start in range(0, len(positions), _VIEWS_AT_ONCE):
    views = np.arange(start, min(start + _VIEWS_AT_ONCE, len(positions)))
    # A short last batch draws its last view again.
    padded = np.resize(views, _VIEWS_AT_ONCE)
    quats = np.empty((_VIEWS_AT_ONCE, 1, 4))
    for quat, view in zip(quats, padded, strict=True):
      mujoco.mju_mat2Quat(quat[0], np.asarray(rotations[view], np.float64).ravel())
    data.mocap_pos.assign(np.asarray(positions, np.float32)[padded, None])
    data.mocap_quat.assign(quats.astype(np.float32))
    mjwarp.kinematics(model, data)
    mjwarp.com_pos(model, data)
    mjwarp.camlight(model, data)
    shape = (_VIEWS_AT_ONCE, size[1], size[0])
    depth = np.zeros((len(views), *shape[1:]), np.float32)
    mjwarp.refit_bvh(model, data, solid)
    for each in (solid, *faint):
      if (depth > 0).all():
        break
      mjwarp.render(model, data, each)
      behind = each.depth_data.numpy().reshape(shape)[: len(views)]
      depth = np.where(depth > 0, depth, behind)
    packed = solid.rgb_data.numpy().reshape(shape)[: len(views)]
    rgb = np.stack([packed >> 16, packed >> 8, packed], -1).astype(np.uint8)
    images.append(shrink(rgb, np.maximum(depth, 0) * along_ray, samples))
  rgb, distance = zip(*images, strict=True)
  return np.concatenate(rgb), np.concatenate(distance)


def shrink(
  rgb: np.ndarray, distance: np.ndarray, samples: int
) -> tuple[np.ndarray, np.ndarray]:
  """Make images smaller by `samples` along each side.

  Colours are averaged as light. Of the distances the middle one is taken, because an
  average would invent surfaces between two objects; a pixel is a hole if most of it is.
  """
  k, height, width = distance.shape
  h, w = height // samples, width // samples
  cells = (k, h, samples, w, samples)
  light = _SRGB_TO_LINEAR[rgb].reshape(*cells, 3).mean((2, 4))
  small = np.round(255 * linear_to_srgb(light)).astype(np.uint8)

  far_holes = np.where(distance > 0, distance, np.inf).reshape(cells)
  sorted_ = np.sort(far_holes.transpose(0, 1, 3, 2, 4).reshape(k, h, w, -1), -1)
  middle = sorted_[..., (samples**2 - 1) // 2]
  return small, np.where(np.isfinite(middle), middle, 0).astype(np.float32)


def _camera_model(size: tuple[int, int], fovy: float) -> mujoco.MjModel:
  spec = mujoco.MjSpec()
  spec.stat.extent = 1
  spec.visual.map.znear = 0.01
  spec.visual.map.zfar = 900  # sees out of the windows, but not the geom below
  # The renderer wants a geom, so there is one where no camera looks.
  spec.worldbody.add_geom(
    type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.001, 0, 0], pos=[0, 0, -1000]
  )
  camera = spec.worldbody.add_body(name="camera", mocap=True)
  camera.add_camera(name="camera", fovy=fovy, resolution=list(size))
  return spec.compile()


def _ray_lengths(size: tuple[int, int], fovy: float) -> np.ndarray:
  """Metres along the ray per metre of depth, (height, width)."""
  width, height = size
  tangent = np.tan(np.radians(fovy / 2))
  x = ((np.arange(width) + 0.5) / width * 2 - 1) * tangent * width / height
  y = ((np.arange(height) + 0.5) / height * 2 - 1) * tangent
  return np.sqrt(1 + x[None] ** 2 + y[:, None] ** 2).astype(np.float32)
