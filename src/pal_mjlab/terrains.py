"""Custom PAL sub-terrains."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
from mjlab.terrains.heightfield_terrains import color_by_height
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.terrains.utils import make_plane
from mjlab.utils.color import brand_ramp

_ORANGE = (0.95, 0.55, 0.15)


@dataclass(kw_only=True)
class BoxStraightStairsTerrainCfg(SubTerrainCfg):
  """Straight, limited-width staircase over a flat floor (no railings).

  A single flight goes up along +x, crosses a landing and goes back down. Its
  sides are open drop-offs, so stepping off laterally means falling to the floor,
  like real stairs without railings. Width, lateral offset and up/down tread are
  sampled per patch, so the staircase is neither centered nor symmetric.
  """

  step_height_range: tuple[float, float]
  """Min and max riser height, in meters. Interpolated by difficulty."""
  tread_range: tuple[float, float] = (0.28, 0.4)
  """Tread depth range, sampled independently for the up and down flights."""
  stair_width_range: tuple[float, float] = (1.0, 1.5)
  """Lateral width range of the staircase, in meters."""
  max_lateral_offset: float = 0.5
  """Max lateral shift of the staircase from the patch center line, in meters."""
  max_steps: int = 4
  """Max number of steps per flight (reduced if they don't fit the patch)."""
  min_landing_length: float = 0.8
  """Min length of the top landing along x, in meters."""
  spawn: Literal["top", "bottom"] = "top"
  """``top``: spawn on the landing (walk down / risk falling off the sides).
  ``bottom``: spawn on the floor before the up flight (walk up)."""
  bottom_spawn_margin: float = 0.9
  """Floor length before the up flight when ``spawn="bottom"``, in meters."""
  end_margin: float = 0.2
  """Floor length kept at the patch ends, in meters."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    geometries = []

    step_height = self.step_height_range[0] + difficulty * (
      self.step_height_range[1] - self.step_height_range[0]
    )
    tread_up = rng.uniform(*self.tread_range)
    tread_down = rng.uniform(*self.tread_range)
    width = rng.uniform(*self.stair_width_range)
    max_offset = min(self.max_lateral_offset, (self.size[1] - width) / 2.0)
    y_center = self.size[1] / 2.0 + rng.uniform(-max_offset, max_offset)

    # Flat floor everywhere, so falling off the sides lands on z=0.
    floor = make_plane(body, self.size, 0.0, center_zero=False)[0]
    geometries.append(TerrainGeometry(geom=floor, color=(0.5, 0.5, 0.5, 1.0)))

    x_start = self.bottom_spawn_margin if self.spawn == "bottom" else self.end_margin
    span = self.size[0] - x_start - self.end_margin
    num_steps = int((span - self.min_landing_length) / (tread_up + tread_down))
    num_steps = max(0, min(self.max_steps, num_steps))
    landing_length = span - num_steps * (tread_up + tread_down)
    landing_height = (num_steps + 1) * step_height

    def add_box(x0: float, x1: float, height: float, t: float) -> None:
      box = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=((x1 - x0) / 2.0, width / 2.0, max(height, 1e-3) / 2.0),
        pos=((x0 + x1) / 2.0, y_center, max(height, 1e-3) / 2.0),
      )
      geometries.append(TerrainGeometry(geom=box, color=brand_ramp(_ORANGE, t)))

    # Up flight, landing, down flight. Solid blocks resting on the floor.
    x = x_start
    for k in range(num_steps):
      add_box(x, x + tread_up, (k + 1) * step_height, k / max(num_steps, 1))
      x += tread_up
    landing_x0 = x
    add_box(x, x + landing_length, landing_height, 1.0)
    x += landing_length
    for k in reversed(range(num_steps)):
      add_box(x, x + tread_down, (k + 1) * step_height, k / max(num_steps, 1))
      x += tread_down

    if self.spawn == "top":
      origin = np.array([landing_x0 + landing_length / 2.0, y_center, landing_height])
    else:
      origin = np.array([x_start / 2.0, y_center, 0.0])
    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class HfConstantRampTerrainCfg(SubTerrainCfg):
  """Square platform surrounded by four planar ramps of constant grade.

  Unlike ``HfPyramidSlopedTerrainCfg``, whose height is the product of the x and y
  ramps (so the grade changes along the way), every face here is a plane: walking
  straight away from the platform keeps the same inclination until the patch
  edge, like a real ramp. The grade is interpolated by difficulty, so the
  curriculum rows give ramps of increasing inclination.

  Not inverted: the platform is on top (spawn there and walk down, or walk up from
  a neighbouring patch). Inverted: the platform is at the bottom of a bowl (spawn
  there and walk up). The patch edges are always at height 0.
  """

  slope_range: tuple[float, float]
  """Min and max grade (rise / run), interpolated by difficulty."""
  platform_width: float = 0.8
  """Side length of the flat square platform at the center, in meters."""
  inverted: bool = False
  """If True, the platform is at the bottom (walk up the ramps)."""
  border_width: float = 0.0
  """Flat border at height 0 around the ramps, in meters."""
  horizontal_scale: float = 0.05
  """Heightfield grid resolution along x and y, in meters per cell."""
  vertical_scale: float = 0.002
  """Heightfield height resolution, in meters per unit."""
  base_thickness_ratio: float = 1.0
  """Ratio of the heightfield base thickness to its maximum surface height."""

  def __post_init__(self) -> None:
    ramp_half = min(self.size) / 2 - self.border_width
    if self.platform_width / 2 >= ramp_half:
      raise ValueError("platform_width leaves no room for the ramps.")

  def heights(self, difficulty: float) -> np.ndarray:
    """Surface height (m) per cell, indexed [x, y]."""
    grade = self.slope_range[0] + difficulty * (
      self.slope_range[1] - self.slope_range[0]
    )
    nx = int(round(self.size[0] / self.horizontal_scale)) + 1
    ny = int(round(self.size[1] / self.horizontal_scale)) + 1
    x = np.linspace(-self.size[0] / 2, self.size[0] / 2, nx)
    y = np.linspace(-self.size[1] / 2, self.size[1] / 2, ny)
    # Chebyshev distance: square level sets, i.e. four planar faces.
    dist = np.maximum(np.abs(x)[:, None], np.abs(y)[None, :])
    inner = self.platform_width / 2
    outer = min(self.size) / 2 - self.border_width
    climb = np.clip(dist, inner, outer) - inner  # Run along the ramp, in meters.
    height = grade * (outer - inner)
    if self.inverted:
      return grade * climb - height  # Platform at the bottom, edges at 0.
    return height - grade * climb  # Platform on top, edges at 0.

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng  # Deterministic for a given difficulty.
    body = spec.body("terrain")
    z = self.heights(difficulty)
    z_min, z_max = float(z.min()), float(z.max())
    span = max(z_max - z_min, self.vertical_scale)
    # MuJoCo hfields lay rows along y and columns along x.
    normalized = np.ascontiguousarray(((z - z_min) / span).T)
    noise = np.rint((z - z_min) / self.vertical_scale).astype(np.int16).T

    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[
        self.size[0] / 2,
        self.size[1] / 2,
        span,
        span * self.base_thickness_ratio,
      ],
      nrow=normalized.shape[0],
      ncol=normalized.shape[1],
      userdata=normalized.flatten().astype(np.float32).tolist(),
    )
    material = color_by_height(spec, noise, unique_id, z_min + normalized * span)
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[self.size[0] / 2, self.size[1] / 2, z_min],
      material=material,
    )
    center_z = float(z[z.shape[0] // 2, z.shape[1] // 2])
    origin = np.array([self.size[0] / 2, self.size[1] / 2, center_z])
    return TerrainOutput(
      origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)]
    )
