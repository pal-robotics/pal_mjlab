"""The shade that simulated things leave on a scanned room and on each other."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

import mujoco_warp as mjwarp
from pal_mjlab.photoreal.bake import bake_probes
from pal_mjlab.photoreal.camera_mount import CameraMount
from pal_mjlab.photoreal.foreground import RaywarpForeground
from pal_mjlab.photoreal.room import (
  EnvRooms,
  Panoramas,
  RoomPool,
  all_of,
  draw_room,
  surface_normal,
)
from pal_mjlab.photoreal.scene_pack import HEADINGS, PROBE_OFFSETS, ScenePack
from pal_mjlab.photoreal.shadows import SceneShadows
from photoreal_rooms import make_room

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

DEVICE = "cuda:0"
BOX, CAPSULE = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
EYE = 1.385
# Looks along +x and 30 degrees down.
MOUNT = CameraMount(
  "eye", "world", (0, 0, EYE), (0.61237, 0.35355, -0.35355, -0.61237), 42.5
)


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
  """An empty room, 7 x 6 m, with a window straight ahead, seen from its middle."""
  eye = np.array([0.0, 0.0, EYE])
  probes = bake_probes(make_room(furniture=False), eye + np.array(PROBE_OFFSETS))
  clear = np.ones((1, HEADINGS), dtype=bool)
  path = tmp_path_factory.mktemp("packs") / "room"
  ScenePack("room", "", "", 0.0, EYE, np.zeros((1, 2)), clear, probes).save(path)
  return path


@pytest.fixture(scope="module")
def pool(folder) -> RoomPool:
  return RoomPool([folder], device=DEVICE)


@pytest.fixture(scope="module")
def evening(folder) -> RoomPool:
  """The same room without a main light."""
  pool = RoomPool([folder], device=DEVICE)
  pool.lights = [(light_map, None) for light_map, _ in pool.lights]
  return pool


def _to_the_window(pool: RoomPool) -> float:
  """Turns the simulation so that its +y axis points to the window."""
  x, y, _ = pool.lights[0][1].direction
  return float(np.arctan2(y, x) - np.pi / 2)


def _draw(
  pool: RoomPool, add_geoms, yaw=0.0, num_envs=1, bumpy=False
) -> SimpleNamespace:
  """The same images without and with shade, and what their pixels show."""
  spec = mujoco.MjSpec()
  matt = spec.add_material(
    name="matt", rgba=[1] * 4, roughness=1, metallic=0, specular=0
  )
  if bumpy:
    slope = np.sin(np.linspace(0, 8 * np.pi, 64, endpoint=False))[None].repeat(64, 0)
    bumps = np.stack([0.8 * slope, 0 * slope, np.sqrt(1 - 0.64 * slope**2)], -1)
    texture = spec.add_texture(
      name="bumps", type=mujoco.mjtTexture.mjTEXTURE_2D, width=64, height=64, nchannel=3
    )
    texture.data = np.uint8(127.5 * (bumps + 1)).tobytes()
    matt.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = "bumps"
  add_geoms(spec.worldbody)
  # Something to draw, behind the camera.
  spec.worldbody.add_geom(type=BOX, size=[0.1] * 3, pos=[-9, 0, 0.1])
  for geom in spec.geoms:
    geom.material = "matt"
  MOUNT.add_to(spec)
  mj_model = spec.compile()
  mj_data = mujoco.MjData(mj_model)
  mujoco.mj_forward(mj_model, mj_data)
  size = (MOUNT.height, MOUNT.width)
  with wp.ScopedDevice(DEVICE):
    model = mjwarp.put_model(mj_model)
    data = mjwarp.put_data(mj_model, mj_data, nworld=num_envs)
    foreground = RaywarpForeground(mj_model, model, data, MOUNT, pool.lights)
    shadows = SceneShadows(mj_model, model, data, *size)
    everyone = torch.arange(num_envs, device=DEVICE)
    turn = torch.full((num_envs,), yaw, device=DEVICE)
    foreground.set_environment(everyone, 0 * everyone, -turn, torch.ones_like(turn))
    chosen = all_of(num_envs, DEVICE)
    foreground.draw(chosen)
    rooms = EnvRooms(num_envs, DEVICE)
    rooms.spot.fill_(0)
    rooms.yaw.fill_(yaw)
    images = []
    for shade in (None, shadows):
      out = wp.zeros((num_envs, *size), dtype=wp.vec3h)
      camera = (data.cam_xpos[:, 0], data.cam_xmat[:, 0], model.cam_fovy[:, 0])
      draw_room(pool, rooms, *camera, foreground, chosen, out, shadows=shade)
      images.append(out.numpy().astype(np.float32))
  before, after = images
  return SimpleNamespace(
    before=before,
    after=after,
    factor=after.sum(-1) / np.maximum(before.sum(-1), 1e-6),
    coverage=foreground.coverage.numpy(),
    geom=foreground.geom.numpy(),
    normal=foreground.normal.numpy().astype(np.float32),
  )


def _on_plane(height: float) -> tuple[np.ndarray, np.ndarray]:
  """Where the pixels' rays meet a level plane, x and y, nan where they do not."""
  tangent = np.tan(np.radians(MOUNT.fovy / 2)) / 60
  row, column = np.mgrid[:120, :212]
  up, left = (59.5 - row) * tangent, (105.5 - column) * tangent
  down = np.radians(30)
  ahead = np.cos(down) + np.sin(down) * up
  drop = np.sin(down) - np.cos(down) * up
  away = np.where(drop > 1e-3, (EYE - height) / np.maximum(drop, 1e-3), np.nan)
  return away * ahead, away * left


def _table(body) -> None:
  body.add_geom(type=BOX, size=[0.4, 0.4, 0.02], pos=[1.6, 0, 0.5])


def test_floor_under_a_table_is_darker(pool) -> None:
  image = _draw(pool, _table)
  x, y = _on_plane(0.0)
  floor = image.coverage[0] == 0
  under = floor & (np.abs(x - 1.6) < 0.1) & (np.abs(y) < 0.2)
  far = floor & (np.abs(y) > 1.8)

  assert under.sum() > 50 and far.sum() > 50
  assert image.factor[0][under].mean() < 0.8
  assert image.factor[0][far].mean() > 0.98


def test_shadow_falls_away_from_the_window(pool) -> None:
  def post(body) -> None:
    body.add_geom(type=BOX, size=[0.1, 0.1, 0.3], pos=[1.8, 0, 0.3])

  image = _draw(pool, post, yaw=_to_the_window(pool))  # the window is to the left
  x, y = _on_plane(0.0)
  floor = (image.coverage[0] == 0) & (np.abs(x - 1.8) < 0.08)
  lit, dark = floor & (y > 0.4) & (y < 0.8), floor & (y < -0.4) & (y > -0.8)

  assert image.factor[0][dark].mean() < image.factor[0][lit].mean() - 0.08


def test_nothing_changes_without_a_table(pool) -> None:
  image = _draw(pool, lambda body: None)

  assert image.before.std() > 0.05
  assert np.array_equal(image.before, image.after)


def test_no_speckles_on_a_side_seen_from_the_edge(evening) -> None:
  turn = np.radians(5) / 2

  def box(body) -> None:  # its left side is long, narrow and slanted in the image
    quat = [np.cos(turn), 0, 0, np.sin(turn)]
    body.add_geom(type=BOX, size=[0.3, 0.1, 0.15], pos=[0.95, -0.18, 0.65], quat=quat)
    body.add_geom(type=BOX, size=[0.6, 0.6, 0.02], pos=[1.2, 0, 0.48])

  image = _draw(evening, box)
  side = (image.coverage[0] == 1) & (image.normal[0, ..., 1] > 0.95)
  inside = side[1:-1] & side[2:] & side[:-2]
  factor = image.factor[0]
  jumps = np.abs(factor[1:-1] - (factor[2:] + factor[:-2]) / 2)[inside]

  assert inside.sum() > 300
  assert jumps.max() < 0.05


def test_a_bumpy_surface_does_not_shade_itself(evening) -> None:
  image = _draw(evening, _table, bumpy=True)
  top = (image.coverage[0] == 1) & (image.normal[0, ..., 2] > 0.99)

  assert top.sum() > 1000
  assert image.factor[0][top].min() > 0.99


def test_no_speckles_away_from_a_box_on_the_floor(evening) -> None:
  def box(body) -> None:
    body.add_geom(type=BOX, size=[0.15, 0.15, 0.15], pos=[1.6, 0, 0.15])

  image = _draw(evening, box)
  x, y = _on_plane(0.0)
  near = np.hypot(np.maximum(np.abs(x - 1.6) - 0.15, 0), np.abs(y) - 0.15)
  factor = image.factor[0]
  floor = (image.coverage[0] == 0) & (x < 3.3) & (np.abs(y) < 2.8)

  assert factor[floor & (near < 0.05)].mean() < 0.85
  assert (floor & (near > 1.5)).sum() > 500
  assert (factor[floor & (near > 1.5)] > 0.998).all()


def test_things_shade_the_table_they_stand_on(evening) -> None:
  def cube_on_table(body) -> None:
    body.add_geom(type=BOX, size=[0.4, 0.8, 0.02], pos=[0.9, 0, 0.78])
    body.add_geom(type=BOX, size=[0.04, 0.04, 0.04], pos=[0.75, 0, 0.84])

  image = _draw(evening, cube_on_table)
  x, y = _on_plane(0.8)
  table = (image.geom[0] == 0) & (image.coverage[0] == 1) & (np.abs(x - 0.75) < 0.03)
  beside, far = np.abs(np.abs(y) - 0.055) < 0.01, np.abs(y) > 0.35

  assert image.factor[0][table & beside].mean() < 0.85
  assert image.factor[0][table & far].mean() > 0.98


def test_collision_shapes_do_not_shade_their_own_robot(evening) -> None:
  def robot(body) -> None:
    arm = body.add_body(name="arm", pos=[1.2, 0, 1.0])
    arm.add_geom(type=BOX, size=[0.05, 0.3, 0.05], group=2, contype=0, conaffinity=0)
    ends = [0, -0.3, 0, 0, 0.3, 0]
    arm.add_geom(type=CAPSULE, size=[0.09, 0, 0], fromto=ends, group=3)

  image = _draw(evening, robot)
  arm = image.coverage[0] == 1

  assert arm.sum() > 500
  assert np.array_equal(image.before[0][arm], image.after[0][arm])


def test_an_environment_looks_the_same_among_many(pool) -> None:
  few, many = (_draw(pool, _table, num_envs=n) for n in (2, 32))

  assert np.allclose(few.after[1], many.after[31], atol=1e-3)


@wp.kernel
def _normals(images: Panoramas, points: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
  i = wp.tid()
  normals[i] = surface_normal(images, 0, points[i], 0.0)


def test_scanned_surfaces_face_the_room(pool) -> None:
  rng = np.random.default_rng(0)
  a, b = rng.uniform(-2, 2, 200), rng.uniform(0.4, 2.6, 200)
  walls = {
    (-1, 0, 0): np.c_[np.full(200, 3.5), a, b],
    (0, 1, 0): np.c_[a, np.full(200, -3.0), b],
    (0, 0, 1): np.c_[a, rng.uniform(-2, 2, 200), np.zeros(200)],
    (0, 0, -1): np.c_[a, rng.uniform(-2, 2, 200), np.full(200, 3.0)],
  }
  for expected, points in walls.items():
    out = wp.zeros(200, dtype=wp.vec3, device=DEVICE)
    at = wp.array(points.astype(np.float32), dtype=wp.vec3, device=DEVICE)
    wp.launch(_normals, 200, [pool.panoramas, at], [out], device=DEVICE)
    off = np.degrees(np.arccos(np.clip(out.numpy() @ expected, -1, 1)))

    assert np.median(off) < 5 and np.percentile(off, 95) < 20
