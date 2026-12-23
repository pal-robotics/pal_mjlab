"""The boxes of the manipulation tasks, by name."""

import numpy as np
import pytest
from pal_mjlab.tasks.manipulation.box_catalog import BOXES
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_spec, eurobox_weight
from test_eurobox import unpainted


def _names(spec) -> list[str]:
  return [geom.name for geom in spec.geoms]


def test_both_designs_come_in_every_height_of_the_catalogue():
  heights = (120, 170, 240, 320, 420)
  names = {
    f"eurobox_{design}_{mm}" for design in ("ribbed", "panelled") for mm in heights
  }
  assert set(BOXES) == names


@pytest.mark.parametrize("name", BOXES)
def test_each_box_has_the_height_in_its_name(name):
  with unpainted():
    model = BOXES[name]().compile()
  mesh = model.geom("eurobox").dataid[0]
  first = model.mesh_vertadr[mesh]
  points = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
  # MuJoCo turns meshes, so that the height is the size of one of three sides.
  assert np.abs(np.ptp(points, 0) - int(name.split("_")[-1]) / 1000).min() < 1e-3


def test_the_crate_we_have_is_the_default():
  with unpainted():
    ours, crate = eurobox_spec(), BOXES["eurobox_ribbed_240"]()
  assert _names(ours) == _names(crate)
  assert sum("_bar_" in name for name in _names(ours)) == 2, (
    "a handle on each short side"
  )


def test_a_higher_crate_weighs_more():
  heights = sorted({int(name.split("_")[-1]) for name in BOXES})
  weights = [eurobox_weight(mm / 1000) for mm in heights]
  assert (np.diff(weights) > 0.2).all()
