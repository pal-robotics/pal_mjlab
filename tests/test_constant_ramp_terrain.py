"""Tests for the constant-grade ramp terrain."""

import mujoco
import numpy as np
import pytest
from pal_mjlab.terrains import HfConstantRampTerrainCfg


def _cfg(**kw):
  return HfConstantRampTerrainCfg(size=(4.0, 4.0), slope_range=(0.0, 0.3), **kw)


@pytest.mark.parametrize("inverted", [False, True])
def test_constant_grade_and_edges(inverted):
  cfg = _cfg(platform_width=0.8, inverted=inverted)
  z = cfg.heights(difficulty=0.5)  # Grade 0.15.
  h = cfg.horizontal_scale
  mid = z.shape[1] // 2
  # Along +x from the platform edge to the patch edge the grade is constant.
  profile = z[mid:, mid]
  x = np.arange(len(profile)) * h
  ramp = x > 0.4 + 1e-6
  grades = np.diff(profile)[ramp[1:]] / h
  sign = 1.0 if inverted else -1.0
  np.testing.assert_allclose(grades, sign * 0.15, atol=1e-6)
  # Flat platform, patch edges at 0, 0.15 * 1.6 m of height difference.
  assert np.ptp(z[mid - 7 : mid + 8, mid - 7 : mid + 8]) < 1e-9
  np.testing.assert_allclose(z[0, :], 0.0, atol=1e-9)
  np.testing.assert_allclose(z[:, -1], 0.0, atol=1e-9)
  assert np.ptp(z) == pytest.approx(0.24)


def test_builds_and_spawns_on_platform():
  for inverted, expected in ((False, 0.48), (True, -0.48)):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = _cfg(inverted=inverted).function(1.0, spec, np.random.default_rng(0))
    assert out.origin[2] == pytest.approx(expected, abs=1e-6)
    model = spec.compile()
    assert model.nhfield == 1


def test_rejects_oversized_platform():
  with pytest.raises(ValueError):
    _cfg(platform_width=4.0)
