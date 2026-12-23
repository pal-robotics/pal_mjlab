"""The blue euro box: its measurements, its open handles, and what happens inside it."""

import mujoco
import numpy as np
import pytest
from pal_mjlab.tasks.manipulation.eurobox.shape import (
  DESIGNS,
  INNER_LENGTH,
  INNER_WIDTH,
  crate_mesh,
  handle_holes,
)
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_spec, eurobox_weight

HEIGHTS = (0.12, 0.22, 0.32)
every_crate = pytest.mark.parametrize("design", DESIGNS)
every_height = pytest.mark.parametrize("height", HEIGHTS)


def _model(height: float, design: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
  model = eurobox_spec(height, design).compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data


def _hit(model, data, start, towards, group: int) -> float:
  """How far a ray gets before it meets a geom of the group, inf if it meets none."""
  groups = np.arange(6, dtype=np.uint8) == group
  geom = np.zeros(1, dtype=np.int32)
  start, towards = np.array(start, float), np.array(towards, float)
  far = mujoco.mj_ray(model, data, start, towards, groups.astype(np.uint8), 1, -1, geom)
  return far if geom[0] >= 0 else np.inf


@every_crate
@every_height
def test_mesh_is_closed(design, height):
  mesh = crate_mesh(height, design)
  edges = np.concatenate([mesh.faces[:, [i, (i + 1) % 3]] for i in range(3)])
  there = {tuple(edge) for edge in edges}
  assert len(there) == len(edges), "an edge is used twice the same way around"
  assert all((b, a) in there for a, b in there), "the surface has a gap"


@every_crate
@every_height
def test_mesh_has_the_catalogue_s_size(design, height):
  points = crate_mesh(height, design).points
  np.testing.assert_allclose(np.ptp(points, 0), (0.6, 0.4, height), atol=1e-3)
  np.testing.assert_allclose(points.min(0), (-0.3, -0.2, 0), atol=1e-3)


@every_crate
@every_height
def test_both_shapes_have_the_same_inside(design, height):
  """What is seen and what is touched agree, within the slope of the walls."""
  model, data = _model(height, design)
  middle, floor = (0.1, 0.1, height / 2), (0.1, 0.1, height)
  for group in (2, 3):
    assert _hit(model, data, floor, (0, 0, -1), group) == pytest.approx(
      height - 0.02, abs=1e-3
    )
    along = _hit(model, data, middle, (1, 0, 0), group) + 0.1
    across = _hit(model, data, middle, (0, 1, 0), group) + 0.1
    assert along == pytest.approx(INNER_LENGTH / 2, abs=2e-3)
    assert across == pytest.approx(INNER_WIDTH / 2, abs=2e-3)


def test_low_crates_have_no_handles():
  for design in DESIGNS:
    assert handle_holes(0.12, design) == []
    assert handle_holes(0.17, design) == []
    assert handle_holes(0.24, design)


@every_crate
@pytest.mark.parametrize("height", (0.22, 0.32))
def test_handles_are_open_in_both_shapes(design, height):
  model, data = _model(height, design)
  for side, hole in handle_holes(height, design):
    x, y = ((1, 0), (0, 1), (-1, 0), (0, -1))[side]
    for group in (2, 3):
      for part in (0.1, 0.5, 0.9):
        for up in (0.1, 0.5, 0.9):
          u = hole.left + part * (hole.right - hole.left)
          z = hole.bottom + up * (hole.top - hole.bottom)
          start = (0.0 * x - y * u, x * u + 0.0 * y, z)
          assert _hit(model, data, start, (x, y, 0), group) == np.inf
      above = (hole.top + height) / 2
      assert _hit(model, data, (0, 0, above), (x, y, 0), group) < 0.31


@every_height
def test_weighs_as_much_as_real_ones(height):
  model, _ = _model(height, "ribbed")
  weight = model.body("eurobox").mass[0]
  assert weight == pytest.approx(eurobox_weight(height))
  assert 1.3 < weight < 2.7
  # A box of the same size and weight, all of it in its walls, turns as hard.
  length, width, up = 0.6, 0.4, height
  solid = weight / 12 * np.array([width**2 + up**2, length**2 + up**2, length**2])
  inertia = np.sort(model.body("eurobox").inertia)
  assert (inertia > np.sort(solid)).sum() >= 2 and (inertia < 3 * solid.max()).all()


@every_crate
def test_has_few_collision_shapes(design):
  for height, most in ((0.12, 5), (0.32, 17)):
    model, _ = _model(height, design)
    touched = model.geom_contype != 0
    assert touched.sum() <= most
    assert (model.geom_type[touched] == mujoco.mjtGeom.mjGEOM_BOX).all()
