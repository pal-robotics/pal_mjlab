"""Panoramas baked from a room whose walls are known."""

import numpy as np
import pytest
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")

from pal_mjlab.photoreal import bake
from pal_mjlab.photoreal.bake import bake_probes, draw_splats, shrink
from pal_mjlab.photoreal.cubemap import (
  FACE_AXES,
  FACE_PIXELS,
  face_directions,
  face_pixel,
  linear_to_srgb,
  srgb_to_linear,
)
from pal_mjlab.photoreal.splats import Splats
from photoreal_rooms import ROOM_CENTRE, ROOM_HALF, join, keep, make_room

needs_gpu = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

_EYE = np.array([0.0, 0.0, 1.3])


@wp.kernel
def _find_pixel(directions: wp.array[wp.vec3], n: wp.int32, pixels: wp.array[wp.vec3]):
  i = wp.tid()
  pixels[i] = face_pixel(directions[i], n)


def _pixels(directions: np.ndarray, n: int) -> np.ndarray:
  flat = wp.array(directions.reshape(-1, 3), dtype=wp.vec3, device="cpu")
  pixels = wp.zeros(flat.shape, dtype=wp.vec3, device="cpu")
  wp.launch(_find_pixel, flat.shape, [flat, n], [pixels], device="cpu")
  return pixels.numpy().reshape(directions.shape)


def test_directions_and_pixels_agree() -> None:
  n = FACE_PIXELS
  directions = face_directions()
  assert directions.shape == (6, n, n, 3)
  assert np.allclose(np.linalg.norm(directions, axis=-1), 1)
  face, row, column = np.meshgrid(
    np.arange(6), np.arange(n), np.arange(n), indexing="ij"
  )
  inside = (
    slice(None),
    slice(1, -1),
    slice(1, -1),
  )  # the border is shared by two faces

  assert np.allclose(
    _pixels(directions, n)[inside],
    np.stack([face, column, row], -1)[inside],
    atol=1e-3,
  )
  # The faces look along +x -x +y -y +z -z.
  looks = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
  )
  assert np.allclose(-FACE_AXES[:, :, 2], looks)
  assert np.allclose(np.linalg.det(FACE_AXES), 1)


def test_no_seam_between_faces() -> None:
  def smooth(d: np.ndarray) -> np.ndarray:
    return np.sin(3 * d[..., 0] + 1) + np.cos(2 * d[..., 1] - 3 * d[..., 2])

  n = FACE_PIXELS
  stored = smooth(face_directions(n))
  rng = np.random.default_rng(0)
  # Everywhere, and up to a pixel to either side of the twelve edges.
  anywhere = rng.normal(size=(20_000, 3))
  edges = rng.uniform(-1, 1, (20_000, 3))
  first = rng.integers(0, 3, len(edges))
  second = (first + rng.integers(1, 3, len(edges))) % 3
  for axis in (first, second):
    side = rng.choice([-1, 1], len(edges))
    edges[np.arange(len(edges)), axis] = side * rng.uniform(1 - 2 / n, 1, len(edges))
  directions = np.concatenate([anywhere, edges])
  directions /= np.linalg.norm(directions, axis=1)[:, None]

  face, column, row = _pixels(directions, n).T
  face = face.astype(int)
  left, top = np.floor(column).astype(int), np.floor(row).astype(int)
  assert left.min() >= 0 and top.min() >= 0 and max(left.max(), top.max()) <= n - 2
  u, v = column - left, row - top
  upper = stored[face, top, left] * (1 - u) + stored[face, top, left + 1] * u
  lower = stored[face, top + 1, left] * (1 - u) + stored[face, top + 1, left + 1] * u

  assert np.abs(upper * (1 - v) + lower * v - smooth(directions)).max() < 1e-3


def test_colour_curves() -> None:
  levels = np.linspace(0, 1, 256)

  assert np.allclose(linear_to_srgb(srgb_to_linear(levels)), levels, atol=1e-6)
  assert srgb_to_linear(np.array(0.5)) == pytest.approx(0.21404, abs=1e-4)


def test_shrinking_averages_light_not_bytes() -> None:
  stripes = np.zeros((1, 6, 90, 3), np.uint8)
  stripes[:, :, ::2] = 255  # two to a pixel
  rgb, _ = shrink(stripes, np.ones((1, 6, 90), np.float32), 2)

  assert rgb.shape == (1, 3, 45, 3)
  assert abs(int(rgb.mean()) - 188) < 4  # half the light; averaging bytes gives 128


def test_shrinking_invents_no_surfaces() -> None:
  distance = np.array([[1, 1, 1, 1, 5, 5, 5, 5, 5], [1, 1, 1, 1, 1, 5, 5, 5, 0]])
  holes = np.array([[2, 2, 2, 2, 2, 0, 0, 0, 0], [2, 2, 2, 2, 0, 0, 0, 0, 0]])
  samples = np.concatenate([distance, holes]).reshape(4, 3, 3).astype(np.float32)
  _, shrunk = shrink(np.zeros((4, 3, 3, 3), np.uint8), samples, 3)

  assert shrunk.ravel().tolist() == [5, 1, 2, 0]


@needs_gpu
def test_distances_are_the_walls() -> None:
  probes = bake_probes(make_room(furniture=False), _EYE[None])
  directions = face_directions()
  walls = ROOM_CENTRE + np.sign(directions) * ROOM_HALF
  with np.errstate(divide="ignore", invalid="ignore"):
    analytic = np.nanmin((walls - _EYE) / directions, axis=-1)

  assert probes.rgb.shape == (1, 6, FACE_PIXELS, FACE_PIXELS, 3)
  assert probes.rgb.dtype == np.uint8 and probes.distance.dtype == np.float16
  assert np.percentile(np.abs(probes.distance[0] - analytic), 99) < 0.02
  # The window is on the +x wall, a little to the left and above the eye.
  bright = np.argwhere(probes.rgb[0].min(-1) > 235)
  assert (bright[:, 0] == 0).mean() > 0.99
  assert (bright[:, 1:].mean(0) < FACE_PIXELS / 2).all()


@needs_gpu
def test_holes_are_marked() -> None:
  room = make_room(furniture=False)
  open_room = keep(room, room.position[:, 2] < 2.95)
  distance = bake_probes(open_room, _EYE[None]).distance[0]

  assert (distance[4, 60:-60, 60:-60] == 0).mean() > 0.95  # up
  assert (distance[5] > 0).all()  # down


@needs_gpu
def test_dark_surface_has_a_distance_although_it_is_nearly_transparent() -> None:
  # Trainers learn black, a screen that is off, as splats that are hardly there.
  y, z = np.meshgrid(np.arange(-1, 1.01, 0.1), np.arange(-1, 1.01, 0.1))
  screen = Splats(
    position=np.stack([0 * y + 2, y, z], -1).reshape(-1, 3).astype("f4"),
    rotation=np.tile(np.float32([1, 0, 0, 0]), (y.size, 1)),
    scale=np.tile(np.float32([0.002, 0.05, 0.05]), (y.size, 1)),
    rgba=np.tile(np.float32([0, 0, 0, 0.1]), (y.size, 1)),
  )
  eye = np.zeros((2, 3), np.float32)
  rgb, distance = draw_splats(screen, eye, FACE_AXES[:2], 20.0, 32, 32)

  assert rgb.max() == 0
  assert distance[0].min() > 1.99 and distance[0].max() < 2.08  # longer to the corners
  assert (distance[1] == 0).all()  # nothing at all on the other side


@needs_gpu
@pytest.mark.parametrize("haze, opacity", [(0.03, 0.2), (0.2, 0.4)])
def test_haze_does_not_lend_its_distance_to_a_dark_surface(haze, opacity) -> None:
  # Both are too transparent to count as solid, but the screen is what one sees.
  y, z = np.meshgrid(np.arange(-1, 1.01, 0.1), np.arange(-1, 1.01, 0.1))

  def sheet(x: float, alpha: float) -> Splats:
    return Splats(
      position=np.stack([0 * y + x, y, z], -1).reshape(-1, 3).astype("f4"),
      rotation=np.tile(np.float32([1, 0, 0, 0]), (y.size, 1)),
      scale=np.tile(np.float32([0.002, 0.05, 0.05]), (y.size, 1)),
      rgba=np.tile(np.float32([0, 0, 0, alpha]), (y.size, 1)),
    )

  scan = join(sheet(1.0, haze), sheet(2.0, opacity))
  _, distance = draw_splats(scan, np.zeros((1, 3), "f4"), FACE_AXES[:1], 20.0, 32, 32)

  assert distance.min() > 1.99 and distance.max() < 2.08


@needs_gpu
def test_nothing_is_too_far_away_to_be_drawn() -> None:
  room = make_room(furniture=False)
  hall = Splats(room.position * 20, room.rotation, room.scale * 20, room.rgba)
  probes = bake_probes(hall, 20 * _EYE[None])
  middle = FACE_PIXELS // 2

  assert probes.distance[0, 0, middle, middle] == pytest.approx(70, abs=1)


@needs_gpu
def test_the_scan_is_stored_and_sorted_once(monkeypatch) -> None:
  # Millions of splats take most of the memory, once for every context made from them.
  made, create = [], bake.mjwarp.create_render_context

  def count(*args, **settings):
    made.append(settings["splat_position"])
    return create(*args, **settings)

  monkeypatch.setattr(bake.mjwarp, "create_render_context", count)
  draw_splats(make_room(furniture=False), _EYE[None], FACE_AXES[:1], 90.0, 32, 32)

  assert len(made) == 1
