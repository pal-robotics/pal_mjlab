"""The main light of a room, and what is left of its light map without it."""

import numpy as np
import pytest
import warp as wp
from pal_mjlab.photoreal.light import (
  glowing,
  restore_highlights,
  split_light,
  whiteness,
)

UP = np.array([0.0, 0.0, 1.0])


def towards(azimuth: float, elevation: float) -> np.ndarray:
  a, e = np.radians([azimuth, elevation])
  return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def directions(height: int = 128) -> tuple[np.ndarray, np.ndarray]:
  """Unit vectors through the pixels of a light map, and the solid angle of each."""
  down = (np.arange(height) + 0.5) / height * np.pi
  left = np.pi - (np.arange(2 * height) + 0.5) / height * np.pi
  down, left = np.meshgrid(down, left, indexing="ij")
  across = np.sin(down)
  unit = np.stack([across * np.cos(left), across * np.sin(left), np.cos(down)], -1)
  return unit, across * (np.pi / height) ** 2


def window_map(azimuth: float, elevation: float, size: float = 20) -> np.ndarray:
  """A round window, `size` degrees wide, in a dim room."""
  unit, _ = directions()
  inside = unit @ towards(azimuth, elevation) > np.cos(np.radians(size / 2))
  return np.where(inside[..., None], 1.0, 0.3).repeat(3, -1).astype(np.float32)


def irradiance(light_map: np.ndarray, normal: np.ndarray) -> np.ndarray:
  unit, area = directions()
  return np.einsum("rcx,rc->x", light_map, np.maximum(unit @ normal, 0) * area)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
  return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


@pytest.mark.parametrize("azimuth, elevation", [(40, 25), (180, 10), (-90, 80)])
def test_main_light_points_at_the_window(azimuth: float, elevation: float) -> None:
  window = restore_highlights(window_map(azimuth, elevation), white=1.0)
  _, light = split_light(window)

  assert light is not None
  assert angle_between(light.direction, towards(azimuth, elevation)) < 2.0


def test_main_light_is_as_wide_as_the_window() -> None:
  _, light = split_light(restore_highlights(window_map(40, 0), white=1.0))

  assert light is not None
  assert light.angle == pytest.approx(20, rel=0.05)


def test_splitting_keeps_the_light() -> None:
  whole = restore_highlights(window_map(40, 25), white=1.0)
  rest, light = split_light(whole)

  assert light is not None
  assert rest.max() < 0.31
  for normal in (UP, towards(40, 25), towards(-90, 0)):
    split = irradiance(rest, normal) + light.colour * max(0, light.direction @ normal)
    assert split == pytest.approx(irradiance(whole, normal), rel=0.05)


def test_dim_room_has_no_main_light() -> None:
  rest, light = split_light(np.full((128, 256, 3), 0.3, np.float32))

  assert light is None and (rest == np.float32(0.3)).all()


def test_dark_room_has_no_main_light() -> None:
  rest, light = split_light(np.zeros((128, 256, 3), np.float32))

  assert light is None and (rest == 0).all()


def tall_map(lowest: float, highest: float) -> np.ndarray:
  """Something white, 30 degrees wide, between two elevations, in a dim room."""
  unit, _ = directions()
  azimuth = np.degrees(np.arctan2(unit[..., 1], unit[..., 0]))
  elevation = np.degrees(np.arcsin(unit[..., 2]))
  inside = (abs(azimuth) < 15) & (elevation > lowest) & (elevation < highest)
  return np.where(inside[..., None], 1.0, 0.3).repeat(3, -1).astype(np.float32)


def test_a_window_glows_down_to_the_floor() -> None:
  white = tall_map(-35, 25).min(-1) > 0.9

  assert (glowing(white) == white).all()


def test_a_worktop_does_not_glow_at_its_far_end() -> None:
  assert not glowing(tall_map(-50, -5).min(-1) > 0.9).any()


def test_main_light_is_the_whole_window() -> None:
  window = restore_highlights(tall_map(-35, 25), white=1.0)
  rest, light = split_light(window)

  assert light is not None and rest.max() < 0.31
  assert angle_between(light.direction, towards(0, -5)) < 3.0


def test_only_what_is_near_white_is_restored() -> None:
  assert restore_highlights(np.full((1, 1, 3), 0.6), white=1.0) == pytest.approx(0.6)
  assert restore_highlights(np.full((1, 1, 3), 0.8), white=0.8) == pytest.approx(9.6)


def test_a_red_lamp_is_not_a_highlight() -> None:
  red = np.array([[[1.0, 0.1, 0.1]]])

  assert restore_highlights(red, white=1.0) == pytest.approx(red)


@wp.kernel
def _highlight(
  linear: wp.array[wp.vec3], white: wp.float32, peak: wp.float32, out: wp.array[wp.vec3]
):
  i = wp.tid()
  out[i] = (1.0 + (peak - 1.0) * whiteness(linear[i], white)) * linear[i]


def test_kernels_restore_the_same_highlights() -> None:
  colours = np.random.default_rng(0).uniform(0, 1, (1000, 3)).astype(np.float32)
  colours[500:] = 0.8 + 0.2 * colours[500:]
  out = wp.zeros(1000, dtype=wp.vec3, device="cpu")
  inputs = [wp.array(colours, dtype=wp.vec3, device="cpu"), 0.9, 12.0]
  wp.launch(_highlight, 1000, inputs, [out], device="cpu")
  expected = restore_highlights(colours[None], white=0.9)[0]

  assert (expected > colours + 0.1).any()
  assert np.allclose(out.numpy(), expected, atol=1e-5, rtol=1e-5)
