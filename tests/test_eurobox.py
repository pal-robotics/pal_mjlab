"""The blue euro box: its measurements, its open handles, and what happens inside it."""

from functools import cache
from itertools import product
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from pal_mjlab.tasks.manipulation.eurobox.shape import (
  DESIGNS,
  INNER_LENGTH,
  INNER_WIDTH,
  MIDDLES,
  SIDE,
  WALL,
  crate_mesh,
  handle_holes,
  outside,
  sheet,
)
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_spec, eurobox_weight
from pal_mjlab.tasks.manipulation.eurobox.surface import BLUES, WEARS, label, plastic

HEIGHTS = (0.12, 0.22, 0.32)
every_crate = pytest.mark.parametrize("design", DESIGNS)
every_height = pytest.mark.parametrize("height", HEIGHTS)


def unpainted():
  """While it lasts, crates come without their textures, which take seconds to make."""
  kinds = ("normal", "orm", *(f"colour_{i}" for i in range(len(BLUES))))
  blank = {kind: np.zeros((4, 4, 3), np.uint8) for kind in kinds}
  name = "pal_mjlab.tasks.manipulation.eurobox.spec.plastic"
  return patch(name, return_value=blank)


@cache
def _model(height: float, design: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
  with unpainted():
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


@every_crate
def test_flat_parts_look_flat(design):
  """Ribs do not bend the light on the panels beside them, and corners look round."""
  mesh = crate_mesh(0.24, design)
  corners = mesh.points[mesh.faces]
  across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
  area = np.linalg.norm(across, axis=1)
  shown = mesh.normals[mesh.normal_faces]  # (faces, 3, 3)
  np.testing.assert_allclose(np.linalg.norm(shown, axis=-1), 1, atol=1e-6)
  off = np.degrees(
    np.arccos(np.clip((shown * across[:, None]).sum(-1) / area[:, None], -1, 1))
  )
  assert off.max() < 25
  middle = np.abs(corners.mean(1))
  on_sides = (middle[:, 0] < 0.25) & (middle[:, 1] < 0.15) & (middle[:, 2] < 0.23)
  assert off[on_sides].max() < 0.1
  round_corners = (middle[:, 0] > 0.28) & (middle[:, 1] > 0.18)
  assert np.median(off[round_corners].max(1)) > 2


@every_crate
@pytest.mark.parametrize("height", (*HEIGHTS, 0.15, 0.24, 0.42))
def test_label_lies_flat_on_the_wall(design, height):
  """It stands out from the plastic by less than a millimetre, and faces -x."""
  model, data = _model(height, design)
  at = data.geom("label").xpos
  assert at[0] < -0.28
  for up, aside in product(np.linspace(-0.023, 0.023, 9), (-0.044, 0, 0.044)):
    start = np.array([-1.0, at[1] + aside, at[2] + up])
    with_label = _hit(model, data, start, (1, 0, 0), 2)
    model.geom("label").group = 5
    without = _hit(model, data, start, (1, 0, 0), 2)
    model.geom("label").group = 2
    assert 0 < without - with_label < 1e-3


def test_plastic_gets_paler_and_rougher_with_wear():
  new, old = (plastic(0.24, "ribbed", wear) for wear in (WEARS[0], WEARS[-1]))
  for maps in (new, old):
    assert set(maps) == {"colour_0", "colour_1", "colour_2", "normal", "orm"}
    assert (maps["orm"][..., 2] == 0).all(), "plastic is no metal"
  assert old["colour_0"][..., 1].std() > 1.5 * new["colour_0"][..., 1].std()
  assert old["orm"][..., 1].mean() > new["orm"][..., 1].mean() + 5
  # The same crate every time, and a flat normal map on average.
  assert (plastic(0.24, "ribbed", WEARS[0])["colour_0"] == new["colour_0"]).all()
  np.testing.assert_allclose(old["normal"].mean((0, 1)), (128, 128, 254), atol=2)


def test_handles_are_not_painted_like_the_underside():
  parts = sheet(0.24, "panelled")
  arrives = plastic(0.24, "panelled", 0.3)["orm"][..., 0] / 255
  texel = np.array(arrives.shape[::-1]) / parts.size
  x, y = (np.array(parts.handles) * texel).astype(int)
  assert arrives[y : y + int(0.06 * texel[1]), x : x + int(0.3 * texel[0])].min() > 0.9
  x, y = (np.array(parts.underside) * texel).astype(int)
  below = arrives[y : y + int(0.3 * texel[1]), x : x + int(0.5 * texel[0])]
  assert below.min() < 0.5 < 0.9 < below.max()


def test_every_blue_and_wear_is_a_material():
  model, _ = _model(0.24, "ribbed")
  names = [model.material(i).name for i in range(model.nmat)]
  assert sum(name.startswith("plastic_") for name in names) == len(BLUES) * len(WEARS)
  assert sum(name.startswith("label_") for name in names) == 3
  assert label(0).std() > 40, "something is printed on it"


def test_the_inside_is_darker_the_deeper_it_is():
  """The shares of open sky agree with rays through the opening of a plain box."""
  height, deep = 0.32, 0.3
  arrives = plastic(height, "ribbed", 0.3)["orm"][..., 0] / 255
  parts = sheet(height, "ribbed")

  def at(corner, x, y) -> float:
    column = int((corner[0] + x) / parts.size[0] * arrives.shape[1])
    return arrives[int((corner[1] + y) / parts.size[1] * arrives.shape[0]), column]

  rng = np.random.default_rng(0)
  out = np.sqrt(rng.random(200_000))
  turn = rng.uniform(0, 2 * np.pi, len(out))
  ways = np.stack([out * np.cos(turn), out * np.sin(turn), np.sqrt(1 - out**2)], 1)
  ahead = ways[:, :2] / ways[:, 2:] * deep
  sky = (np.abs(ahead) < (INNER_LENGTH / 2, INNER_WIDTH / 2)).all(1).mean()
  floor = at(parts.floor, 0.3, 0.2)
  assert floor == pytest.approx(0.2 + 0.8 * sky, abs=0.01)
  # From the middle of the long wall, 0.2 m under the rim.
  side, up, across = ways.T
  reach = 0.2 / np.maximum(up, 1e-9)
  through = (up > 0) & (across * reach < INNER_WIDTH)
  through &= np.abs(side * reach) < INNER_LENGTH / 2
  wall = at(parts.inside, MIDDLES[1], height - 0.2)
  assert wall == pytest.approx(0.2 + 0.8 * through.mean(), abs=0.01)
  assert (
    at(parts.floor, 0.03, 0.03) < floor < at(parts.outside, MIDDLES[1] + 0.15, 0.15)
  )


def test_hollows_between_the_ribs_are_dark():
  """The sides of the ribs have texture of their own, darkest where they meet the wall."""
  shape, parts = outside(0.24, "ribbed"), sheet(0.24, "ribbed")
  arrives, roughness, _ = np.moveaxis(plastic(0.24, "ribbed", 0.3)["orm"], -1, 0) / 255

  def at(around: float, up: float = 0.15, image=arrives) -> float:
    x = np.interp(around, shape.around, shape.flat_around) / parts.size[0]
    y = np.interp(up, shape.up, shape.flat_up) / parts.size[1]
    return image[int(y * image.shape[0]), int(x * image.shape[1])]

  edge = MIDDLES[1] + 0.0585 + 0.0015  # of an upright rib of the long side
  top, foot, panel = at(edge - 0.0015), at(edge + 0.0002), at(edge + 0.09)
  assert foot < 0.8 * panel and top > 0.9 and panel > 0.9
  side = at(edge - 0.0002, image=roughness)
  assert side > 0.9 > 0.6 > at(edge + 0.09, image=roughness), "it reflects the room"
  widths = np.diff(np.interp([edge - 0.0005, edge], shape.around, shape.flat_around))
  assert widths[0] > 0.8 * (SIDE - WALL)
