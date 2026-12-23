"""The baked room behind the robot, against the splats it was baked from."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")

from pal_mjlab.photoreal.bake import bake_probes, draw_splats
from pal_mjlab.photoreal.cubemap import linear_to_srgb, srgb_to_linear
from pal_mjlab.photoreal.report import psnr, random_views
from pal_mjlab.photoreal.room import EnvRooms, RoomPool, draw_room, pack_srgb
from pal_mjlab.photoreal.scene_pack import (
  HEADINGS,
  PROBE_OFFSETS,
  ScenePack,
  make_pack,
)
from photoreal_rooms import join, keep, make_room, pole

DEVICE = "cuda:0"
WIDTH, HEIGHT, FOVY = 212, 120, 42.5
needs_gpu = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
  path = tmp_path_factory.mktemp("packs") / "room"
  make_pack(make_room(), "room", "made up", "CC0", spots=3).save(path)
  return path


@pytest.fixture(scope="module")
def pack(folder: Path) -> ScenePack:
  return ScenePack.load(folder)


@pytest.fixture(scope="module")
def pool(folder: Path) -> RoomPool:
  return RoomPool([folder], device=DEVICE)


def _turned(yaw: np.ndarray) -> np.ndarray:
  """(k, 3, 3) turns about the vertical."""
  c, s, o = np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)
  return np.stack([c, -s, o, s, c, o, o, o, o + 1], -1).reshape(-1, 3, 3)


def _empty(count: int) -> SimpleNamespace:
  shape = (count, HEIGHT, WIDTH)
  return SimpleNamespace(
    linear=wp.zeros(shape, dtype=wp.vec3, device=DEVICE),
    coverage=wp.zeros(shape, dtype=wp.float32, device=DEVICE),
  )


def _draw(pool, pack, spot, position, rotation, yaw, origin, foreground=None, **kwargs):
  """Draw cameras given in the room, for robots that stand elsewhere in the world."""
  count = len(position)
  rooms = EnvRooms(count, DEVICE)
  rooms.spot.assign(spot.astype(np.int32))
  rooms.yaw.assign(yaw.astype(np.float32))
  rooms.origin.assign(origin.astype(np.float32))
  on_floor = np.c_[pack.spot_xy[spot], np.full(count, pack.floor_z)]
  back = _turned(-yaw)
  in_world = np.einsum("kij,kj->ki", back, position - on_floor) + origin
  out = kwargs.pop("out", None)
  if out is None:
    out = wp.zeros((count, HEIGHT, WIDTH), dtype=wp.uint32, device=DEVICE)
  active = kwargs.pop("active", wp.ones(count, dtype=wp.int32, device=DEVICE))
  linear = kwargs.pop("linear", None)
  if linear is None:
    linear = wp.zeros((count, HEIGHT, WIDTH), dtype=wp.vec3h, device=DEVICE)
  draw_room(
    pool,
    rooms,
    wp.array(in_world.astype(np.float32), dtype=wp.vec3, device=DEVICE),
    wp.array((back @ rotation).astype(np.float32), dtype=wp.mat33, device=DEVICE),
    wp.array(np.float32([FOVY]), device=DEVICE),
    foreground or _empty(count),
    active,
    linear,
    **kwargs,
  )
  pack_srgb(linear, active, out)
  images = out.numpy().view(np.uint8).reshape(count, HEIGHT, WIDTH, 4)
  return images[..., :3].copy()


@needs_gpu
def test_close_to_the_real_splats(pool, pack) -> None:
  rng = np.random.default_rng(1)
  spot = np.arange(48) % pool.num_spots
  position, rotation = random_views(pack, spot, rng)
  yaw = rng.uniform(-np.pi, np.pi, 48)
  origin = np.c_[rng.uniform(-50, 50, (48, 2)), np.zeros(48)]
  images = _draw(pool, pack, spot, position, rotation, yaw, origin)
  reference, _ = draw_splats(make_room(), position, rotation, FOVY, WIDTH, HEIGHT)

  assert psnr(images, reference) > 31.5  # 32.2 while planning


@needs_gpu
def test_more_rays_come_closer_to_the_splats(pool, pack) -> None:
  spot, still = np.arange(16) % pool.num_spots, np.zeros(16)
  position, rotation = random_views(pack, spot, np.random.default_rng(2))
  reference, _ = draw_splats(make_room(), position, rotation, FOVY, WIDTH, HEIGHT)
  views = (pool, pack, spot, position, rotation, still, np.zeros((16, 3)))
  one, four = (psnr(_draw(*views, samples=n), reference) for n in (1, 2))

  assert four > one + 0.3


@needs_gpu
def test_thin_things_close_by_stay_whole(tmp_path) -> None:
  # Every panorama sees the wall behind the post too, and must not settle for it.
  splats = join(make_room(furniture=False), pole(1.4, 0.0))
  eye = np.array([0.0, 0.0, 1.385])
  probes = bake_probes(splats, eye + np.array(PROBE_OFFSETS))
  clear = np.eye(1, HEADINGS, dtype=bool)  # along +x, to the post
  pack = ScenePack("post", "", "", 0.0, eye[2], np.zeros((1, 2)), clear, probes)
  pack.save(tmp_path)
  spot = np.zeros(16, int)
  position, rotation = random_views(pack, spot, np.random.default_rng(5))
  images = _draw(
    RoomPool([tmp_path], device=DEVICE),
    pack,
    spot,
    position,
    rotation,
    np.zeros(16),
    np.zeros((16, 3)),
  )
  reference, _ = draw_splats(splats, position, rotation, FOVY, WIDTH, HEIGHT)
  post, drawn = (i[..., 0].astype(int) - i[..., 1] > 60 for i in (reference, images))
  core = post & np.roll(post, 1, 2) & np.roll(post, -1, 2)  # without its soft rim

  assert core.sum() > 5_000
  assert drawn[core].mean() > 0.98
  assert drawn.sum() < 1.05 * post.sum()


@needs_gpu
def test_what_the_nearest_panoramas_miss_comes_from_the_others(folder, pack) -> None:
  # The camera stands between the first and the third panorama. Both see only a void.
  pool = RoomPool([folder], num_spots=1, device=DEVICE)
  distance, colour = pool.panoramas.distance.numpy(), pool.panoramas.colour.numpy()
  distance[[0, 2]], colour[[0, 2]] = 0, 0xFF00FF
  pool.panoramas.distance.assign(distance)
  pool.panoramas.colour.assign(colour)
  spot, still = np.zeros(8, int), np.zeros(8)
  _, rotation = random_views(pack, spot, np.random.default_rng(3))
  position = np.tile(pack.probes.position[[0, 2]].mean(0) + [0.05, 0, 0], (8, 1))
  images = _draw(pool, pack, spot, position, rotation, still, np.zeros((8, 3)))
  reference, _ = draw_splats(make_room(), position, rotation, FOVY, WIDTH, HEIGHT)

  right = np.abs(images.astype(int) - reference).max(-1) < 40
  assert right.mean() > 0.97  # the rest is hidden from the other two as well


@needs_gpu
def test_what_only_one_panorama_sees_is_a_flaw_of_the_scan(folder, pack) -> None:
  # The nearest panorama has a pink stain in mid-air. The other three look through it.
  pool = RoomPool([folder], num_spots=1, device=DEVICE)
  distance, colour = pool.panoramas.distance.numpy(), pool.panoramas.colour.numpy()
  distance[0, :4, 200:280, 200:280] *= 0.6
  colour[0, :4, 200:280, 200:280] = 0xFF00FF
  pool.panoramas.distance.assign(distance)
  pool.panoramas.colour.assign(colour)
  spot = np.zeros(8, int)
  _, rotation = random_views(pack, spot, np.random.default_rng(3))
  position = np.tile(pack.probes.position[0] - [0.04, 0, 0], (8, 1))
  images = _draw(pool, pack, spot, position, rotation, np.zeros(8), np.zeros((8, 3)))
  red, green, blue = np.moveaxis(images.astype(int), -1, 0)

  assert ((red > green + 100) & (blue > green + 100)).mean() < 0.001


@needs_gpu
def test_bars_thinner_than_a_pixel_keep_their_light(tmp_path) -> None:
  # Most pixel centres miss a 6 mm bar 1.4 m away, where a pixel spans 9 mm.
  splats = join(make_room(furniture=False), pole(1.4, 0.0, half=0.003))
  eye = np.array([0.0, 0.0, 1.385])
  probes = bake_probes(splats, eye + np.array(PROBE_OFFSETS))
  clear = np.eye(1, HEADINGS, dtype=bool)
  pack = ScenePack("bar", "", "", 0.0, eye[2], np.zeros((1, 2)), clear, probes)
  pack.save(tmp_path)
  spot = np.zeros(32, int)
  position, rotation = random_views(pack, spot, np.random.default_rng(6))
  views = (pack, spot, position, rotation, np.zeros(32), np.zeros((32, 3)))
  images = _draw(RoomPool([tmp_path], device=DEVICE), *views)
  reference, _ = draw_splats(splats, position, rotation, FOVY, WIDTH, HEIGHT)
  redness = [
    np.maximum(i[..., 0].astype(int) - i[..., 1] - 30, 0).sum()
    for i in (reference, images)
  ]
  print("bar keeps", redness[1] / redness[0])

  assert redness[1] == pytest.approx(redness[0], rel=0.1)


@needs_gpu
def test_near_things_leave_no_outline_on_what_is_behind(tmp_path) -> None:
  splats = join(make_room(furniture=False), pole(1.4, 0.0, half=0.04))
  eye = np.array([0.0, 0.0, 1.385])
  probes = bake_probes(splats, eye + np.array(PROBE_OFFSETS))
  clear = np.eye(1, HEADINGS, dtype=bool)
  pack = ScenePack("post", "", "", 0.0, eye[2], np.zeros((1, 2)), clear, probes)
  pack.save(tmp_path)
  spot = np.zeros(32, int)
  position, rotation = random_views(pack, spot, np.random.default_rng(7))
  views = (pack, spot, position, rotation, np.zeros(32), np.zeros((32, 3)))
  images = _draw(RoomPool([tmp_path], device=DEVICE), *views)
  reference, _ = draw_splats(splats, position, rotation, FOVY, WIDTH, HEIGHT)
  post, drawn = (i[..., 0].astype(int) - i[..., 1] for i in (reference, images))
  near = post > 20
  for _ in range(2):  # two pixels around the post
    near = near | np.roll(near, 1, 2) | np.roll(near, -1, 2)
  stray = (drawn - post > 20) & ~near
  print("stray pixels per post pixel", stray.sum() / near.sum())

  assert stray.sum() < 0.01 * near.sum()


@needs_gpu
def test_same_room_far_from_the_origin(pool, pack) -> None:
  spot = np.zeros(4, int)
  position, rotation = random_views(pack, spot, np.random.default_rng(2))
  yaw = np.full(4, 0.7)
  near, far = (
    _draw(pool, pack, spot, position, rotation, yaw, np.tile(origin, (4, 1)))
    for origin in ([0.0, 0.0, 0.0], [180.0, -240.0, 0.0])
  )

  assert near.std() > 20
  # Rounding moves a few rays across the edge of a pixel of the panorama.
  assert np.percentile(np.abs(near.astype(int) - far.astype(int)), 99.5) <= 2


@needs_gpu
def test_covered_pixels_are_the_foreground(pool, pack) -> None:
  spot = np.zeros(3, int)
  view = random_views(pack, spot[:1], np.random.default_rng(3))
  position, rotation = (np.repeat(v, 3, 0) for v in view)
  foreground = _empty(3)
  coverage = np.array([0.0, 0.5, 1.0], np.float32)
  foreground.coverage.assign(np.tile(coverage[:, None, None], (1, HEIGHT, WIDTH)))
  linear = np.array([0.0, 0.1, 0.2], np.float32)
  foreground.linear.assign(np.tile(linear[:, None, None, None], (1, HEIGHT, WIDTH, 3)))
  room, half, covered = _draw(
    pool, pack, spot, position, rotation, np.zeros(3), np.zeros((3, 3)), foreground
  )
  mixed = 255 * linear_to_srgb(0.1 + 0.5 * srgb_to_linear(room / 255))

  assert (covered == round(float(255 * linear_to_srgb(np.array(0.2))))).all()
  assert np.abs(half - mixed).max() <= 1.5


@needs_gpu
def test_inactive_environments_keep_their_image(pool, pack) -> None:
  spot = np.zeros(2, int)
  position, rotation = random_views(pack, spot, np.random.default_rng(4))
  out = wp.full((2, HEIGHT, WIDTH), wp.uint32(7), dtype=wp.uint32, device=DEVICE)
  active = wp.array([0, 1], dtype=wp.int32, device=DEVICE)
  still = (np.zeros(2), np.zeros((2, 3)))
  _draw(pool, pack, spot, position, rotation, *still, active=active, out=out)

  assert (out.numpy()[0] == 7).all()
  assert out.numpy()[1].std() > 0


@needs_gpu
def test_environments_without_a_room_are_black(pool) -> None:
  rooms = EnvRooms(1, DEVICE)
  out = wp.ones((1, HEIGHT, WIDTH), dtype=wp.vec3h, device=DEVICE)
  camera = wp.zeros(1, dtype=wp.vec3, device=DEVICE)
  turn = wp.array(np.eye(3, dtype="f4")[None], dtype=wp.mat33, device=DEVICE)
  fovy = wp.array(np.float32([FOVY]), device=DEVICE)
  active = wp.ones(1, dtype=wp.int32, device=DEVICE)
  draw_room(pool, rooms, camera, turn, fovy, _empty(1), active, out)

  assert (out.numpy() == 0).all()


@needs_gpu
def test_equirect_matches_the_panorama(pool, pack) -> None:
  light = pool.equirect(0)
  assert light.shape == (128, 256, 3) and light.dtype == np.float32

  # The window is on the +x wall at y = 0.5, z = 1.6: just left of the centre column.
  eye = pack.probes.position[0]
  to_window = np.array([3.5, 0.5, 1.6]) - eye
  azimuth = np.arctan2(to_window[1], to_window[0])
  elevation = np.arctan2(to_window[2], np.linalg.norm(to_window[:2]))
  row, column = (0.5 - elevation / np.pi) * 128, (0.5 - azimuth / (2 * np.pi)) * 256
  bright = np.argwhere(light.min(-1) > 0.9)

  assert np.abs(bright.mean(0) + 0.5 - [row, column]).max() < 1.5
  assert light.mean() == pytest.approx(
    srgb_to_linear(pack.probes.rgb[0] / 255).mean(), rel=0.1
  )


@needs_gpu
def test_window_is_the_main_light(pool, pack) -> None:
  rest, light = pool.lights[0]
  # From the height of a table, where the light matters, not from the camera above it.
  at_table = np.array([*pack.probes.position[0, :2], pack.floor_z + 0.9])
  to_window = np.array([3.5, 0.5, 1.6]) - at_table

  assert light is not None
  assert light.direction @ to_window / np.linalg.norm(to_window) > np.cos(np.radians(3))
  assert light.colour.min() > 0
  # What the window leaves behind is as bright as the wall it is in.
  assert rest.max() < 1.05 and pool.equirect(0, peak=12.0).max() > 5


@needs_gpu
def test_white_table_is_not_a_lamp(folder) -> None:
  pool = RoomPool([folder], num_spots=1, device=DEVICE)
  colour = np.full_like(pool.panoramas.colour.numpy(), 0x606060)
  colour[0, 0, 330:400, 150:330] = 0xFFFFFF  # straight ahead, 20 to 30 degrees down
  pool.panoramas.colour.assign(colour)

  assert pool.equirect(0, peak=12.0).max() < 1.01
  assert pool.lights[0][1] is None


@needs_gpu
def test_a_window_down_to_the_floor_has_no_line_across(tmp_path) -> None:
  room = make_room(furniture=False)
  x, y, z = room.position.T
  door = (x > 3.45) & (abs(y - 0.5) < 0.8) & (z < 2.2)
  room.rgba[door, :3] = 0.98
  eye = np.array([0.0, 0.0, 1.385])
  probes = bake_probes(room, eye + np.array(PROBE_OFFSETS))
  clear = np.ones((1, HEADINGS), dtype=bool)
  pack = ScenePack("door", "", "", 0.0, eye[2], np.zeros((1, 2)), clear, probes)
  pack.save(tmp_path)
  pool = RoomPool([tmp_path], device=DEVICE)

  # Level, looking along +x: the door goes from 13 degrees up to 22 degrees down.
  level = np.array([[[0, 0, -1], [-1, 0, 0], [0, 1, 0]]], dtype=float)
  still = np.zeros(1)
  linear = wp.zeros((1, HEIGHT, WIDTH), dtype=wp.vec3h, device=DEVICE)
  _draw(
    pool,
    pack,
    np.zeros(1, int),
    eye[None],
    level,
    still,
    np.zeros((1, 3)),
    linear=linear,
    peak=12.0,
  )
  door_column = linear.numpy()[0, :, WIDTH // 2 - 23, :].min(-1).astype(float)
  shows = door_column > 0.8

  assert shows.sum() > 80
  assert door_column[shows][2:-2].min() > 6


@needs_gpu
def test_gaps_in_the_scan_light_like_the_rest_of_the_room(tmp_path) -> None:
  room = make_room(furniture=False)
  splats = keep(room, room.position[:, 2] < 2.9)  # no ceiling
  eye = np.array([0.0, 0.0, 1.385])
  probes = bake_probes(splats, eye + np.array(PROBE_OFFSETS))
  clear = np.ones((1, HEADINGS), dtype=bool)
  ScenePack("open", "", "", 0.0, eye[2], np.zeros((1, 2)), clear, probes).save(tmp_path)
  light = RoomPool([tmp_path], device=DEVICE).equirect(0)
  above, around = light[:10], light[54:74]

  assert (probes.distance[0, 4] == 0).mean() > 0.9
  assert above.mean() == pytest.approx(around.mean(), rel=0.25)
  assert above.std() < 0.01


@needs_gpu
def test_what_is_far_away_lights_the_room_too(folder, pack) -> None:
  pool = RoomPool([folder], num_spots=1, device=DEVICE)
  distance, colour = pool.panoramas.distance.numpy(), pool.panoramas.colour.numpy()
  distance[0, 0, 120:360, 120:360] = 40.0  # a garden, straight ahead along +x
  colour[0, 0, 120:360, 120:360] = 0xFFFFFF
  pool.panoramas.distance.assign(distance)
  pool.panoramas.colour.assign(colour)

  assert pool.equirect(0)[60:68, 124:132].min() > 0.99


def test_no_scene_packs_is_an_error_that_says_so() -> None:
  with pytest.raises(ValueError, match="no scene packs"):
    RoomPool([])


@needs_gpu
def test_pool_takes_spots_from_every_pack(folder, pool) -> None:
  shared = RoomPool([folder, folder], num_spots=4, device=DEVICE)

  assert shared.num_spots == 4 and pool.num_spots == 3
  # First spot of each pack, then the second of each.
  assert torch.equal(shared.clear_headings, pool.clear_headings[[0, 0, 1, 1]])
  assert np.array_equal(shared.equirect(2), pool.equirect(1))
