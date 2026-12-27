"""Any background behind any scenario: put where it belongs, or simply a room to stand in. And
what the robot sees of the picking station before it."""

import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest
import torch
import warp as wp
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from pal_mjlab.photoreal.backgrounds import background_shares
from pal_mjlab.photoreal.bake import FACE_PIXELS, Probes
from pal_mjlab.photoreal.randomize import UNCHANGED
from pal_mjlab.photoreal.room import _hold
from pal_mjlab.photoreal.scene_pack import HEADINGS, PROBE_OFFSETS, ScenePack
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing.camera import PackingCameraCfg, look_events
from pal_mjlab.tasks.manipulation.packing.env_cfg import packing_env_cfg
from pal_mjlab.tasks.manipulation.scenarios import LIBRARY
from pal_mjlab.tasks.manipulation.scenarios.background import stand_in_background
from pal_mjlab.tasks.manipulation.scenarios.picking_station import (
  PickingStation,
)
from pal_mjlab.tasks.manipulation.scenarios.places import places
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from test_eurobox import unpainted

pytest.importorskip("raywarp")
pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)
SPOTS = np.array([[-0.18, 0.25], [-0.18, -0.25], [-0.7, 0.0]], np.float32)


def _grey_room(name: str, spots: np.ndarray, grey: int, belongs: str = "") -> ScenePack:
  """Grey walls 4 m away all around each spot."""
  eyes = np.c_[spots, np.full(len(spots), 1.46)]
  positions = (eyes[:, None] + np.array(PROBE_OFFSETS)).reshape(-1, 3)
  shape = (len(positions), 6, FACE_PIXELS, FACE_PIXELS)
  return ScenePack(
    name=name,
    source="made up",
    licence="CC0",
    floor_z=0.0,
    camera_height=1.46,
    spot_xy=spots,
    clear_headings=np.ones((len(spots), HEADINGS), bool),
    probes=Probes(
      position=positions.astype(np.float32),
      rgb=np.full((*shape, 3), grey, np.uint8),
      distance=np.full(shape, 4.0, np.float16),
    ),
    belongs_to=belongs,
  )


@pytest.fixture(scope="module")
def data(tmp_path_factory):
  folder = tmp_path_factory.mktemp("data")
  hall = _grey_room("hall", SPOTS, 120, "mecalux_pick_station")
  hall.save(folder / "scans/mecalux_showroom/hall")
  _grey_room("room", SPOTS[2:], 60).save(folder / "scans/room")
  _grey_room("open", SPOTS, 90).save(folder / "scans/mecalux_showroom/open")
  (folder / "scans/showroom_rooms.txt").write_text(
    "mecalux_showroom/hall\nmecalux_showroom/open\n"
  )
  (folder / "scans/training_rooms.txt").write_text("room\n")
  (folder / "scans/test_rooms.txt").write_text("garage/pack\n")
  (folder / "scans/textures").mkdir()
  (folder / "scans/textures/library.json").write_text(json.dumps({}))
  return folder


def _make_env(data, scenarios, robots: int, backgrounds: str) -> ManagerBasedRlEnv:
  """With the camera, but without the network that reads its images."""
  cfg = packing_env_cfg(scenarios, robots)
  cfg.scene.sensors = (PackingCameraCfg(backgrounds=backgrounds), *cfg.scene.sensors)
  cfg.events |= look_events(scenarios)
  cfg.events["look"].params |= {"ranges": UNCHANGED}
  with unpainted(), pytest.MonkeyPatch.context() as patch:
    patch.setenv("PAL_PHOTOREAL_DATA", str(data))
    return ManagerBasedRlEnv(cfg, get_test_device())


@pytest.fixture(scope="module")
def env(data):
  env = _make_env(data, [PickingStation()], 6, "showroom")
  env.reset(seed=0)
  still = torch.zeros((env.num_envs, 18), device=env.device)
  still[:, -2:] = 1
  for _ in range(6):
    env.step(still)
  yield env
  env.close()


def _rooms(camera) -> tuple[torch.Tensor, ...]:
  rooms = camera.rooms
  spot = wp.to_torch(rooms.spot).long()
  points = wp.to_torch(camera.pool.spot_points)[spot]
  return spot, points, wp.to_torch(rooms.origin), wp.to_torch(rooms.yaw)


def test_the_showroom_stands_where_the_station_does(env) -> None:
  camera = env.scene["camera"]
  assert camera.data.rgb.shape == (6, 120, 212, 3)
  _, points, origin, yaw = _rooms(camera)
  eye = wp.to_torch(camera._data.cam_xpos)[:, camera.camera_id]
  x, y, z = (eye - origin).unbind(1)
  cos, sin = yaw.cos(), yaw.sin()
  in_room = points + torch.stack([cos * x - sin * y, sin * x + cos * y, z], 1)

  station = env.scene["station"].data.root_link_pose_w
  at_station = quat_apply_inverse(station[:, 3:], eye - station[:, :3])
  assert torch.allclose(in_room, at_station, atol=1e-3)
  side = places(env).layouts["picking_station"]["side"]
  own = torch.tensor(SPOTS, device=env.device)[torch.where(side > 0, 0, 1)]
  assert torch.allclose(points[:, :2], own), "the spot at its own opening"
  assert (at_station[:, :2] - points[:, :2]).norm(dim=1).max() < 0.2


def test_the_robot_sees_the_station_whole(env) -> None:
  """Every pixel shows what MuJoCo's own rays meet, near and far."""
  camera, model = env.scene["camera"], env.sim.mj_model
  _ = camera.data
  shown = camera.foreground.geom.numpy()
  data, height, width = mujoco.MjData(model), *shown.shape[1:]
  names = ("geom_pos", "geom_size")
  before = {name: getattr(model, name).copy() for name in names}
  number = camera.camera_id
  tall = np.tan(np.radians(model.cam_fovy[number]) / 2)
  y, x = np.mgrid[0:height, 0:width]
  right = ((x + 0.5) / width * 2 - 1) * tall * width / height
  rays = np.stack(
    [right, (1 - (y + 0.5) / height * 2) * tall, -np.ones_like(right)], -1
  )
  rays = (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).reshape(-1, 3)
  for robot in range(2):
    for name in ("qpos", "mocap_pos", "mocap_quat"):
      getattr(data, name)[:] = getattr(env.sim.data, name)[robot].cpu().numpy()
    for name in names:
      getattr(model, name)[:] = getattr(env.sim.model, name)[robot].cpu().numpy()
    mujoco.mj_forward(model, data)
    towards = rays @ data.cam_xmat[number].reshape(3, 3).T
    found, away = np.full(len(rays), -1, np.int32), np.zeros(len(rays))
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    torso = model.cam_bodyid[number]
    eye = data.cam_xpos[number]
    args = (eye, towards.ravel(), groups, 1, torso, found, away, None, len(rays), 50.0)
    mujoco.mj_multiRay(model, data, *args)
    same = found.reshape(height, width) == shown[robot]
    assert same.mean() > 0.97
  for name, value in before.items():
    getattr(model, name)[:] = value


def test_only_the_light_at_the_goal_is_on(env) -> None:
  camera, model = env.scene["camera"], env.sim.mj_model
  table = wp.to_torch(camera.foreground._model.mat_texid)
  glow = mujoco.mjtTextureRole.mjTEXROLE_EMISSIVE
  lights = [model.material(f"station/station_light_{n}").id for n in range(1, 7)]
  on = model.material("station/station_light_on").id
  shining = table[: env.num_envs, lights, glow] == int(model.mat_texid[on, glow])
  side = places(env).layouts["picking_station"]["side"]
  wanted = torch.where(side > 0, 2, 3)  # the third or the fourth from the left
  assert torch.equal(shining.sum(1), torch.ones_like(wanted))
  assert torch.equal(shining.int().argmax(1), wanted)


def _in_station(env) -> torch.Tensor:
  """Where the room has the station's own origin, (n, 2), by how the room is placed now."""
  _, points, origin, yaw = _rooms(env.scene["camera"])
  x, y, _ = (env.scene["station"].data.root_link_pos_w - origin).unbind(1)
  cos, sin = yaw.cos(), yaw.sin()
  return points[:, :2] + torch.stack([cos * x - sin * y, sin * x + cos * y], 1)


def test_every_background_goes_with_every_scenario(data) -> None:
  """Robots at the table and at the station, in a showroom and in any room."""
  env = _make_env(data, LIBRARY, 24, "rooms,showroom")
  env.reset(seed=0)
  camera, here = env.scene["camera"], places(env)
  _ = camera.data
  spot, *_ = _rooms(camera)
  owners = [camera.pool.belongs_to[number] for number in spot.tolist()]
  at_home = torch.tensor([bool(owner) for owner in owners], device=env.device)
  in_showroom = camera.pool.group_of_spot[spot] == 1
  at_station = here.which == 1
  assert at_home[at_station & in_showroom].all(), "not with another station behind it"
  for one in (at_station, ~at_station):
    for other in (in_showroom, ~in_showroom):
      assert (one & other).any(), "each combination comes up"
  off = _in_station(env).norm(dim=1)
  assert off[at_station & in_showroom].max() < 1e-3, "the station is where it belongs"
  assert off[at_station & ~in_showroom].min() > 0.05, "elsewhere it is somewhere"
  env.close()


def test_backgrounds_come_up_by_their_shares(data, capsys) -> None:
  """However many places each has, and in every scenario."""
  env = _make_env(data, LIBRARY, 24, "rooms:3,showroom:1")
  assert (
    "7 of 7 places (rooms 1 of 1, showroom 6 of 6), 0.2 GB" in capsys.readouterr().out
  )
  camera, at_station = env.scene["camera"], places(env).which == 1
  everyone, seen = torch.arange(24, device=env.device), []
  env.reset(seed=0)
  for _ in range(200):
    stand_in_background(env, everyone, "camera")
    spot = wp.to_torch(camera.rooms.spot).long()
    seen.append(camera.pool.group_of_spot[spot] == 1)
  share = torch.stack(seen).float().mean(0)
  for robots in (at_station, ~at_station):
    assert share[robots].mean().item() == pytest.approx(0.25, abs=0.04)
  env.close()


def test_what_there_is_no_space_for_is_left_out_by_the_shares() -> None:
  assert _hold(200, [48, 102], [3, 1]) == [48, 102]
  assert _hold(128, [48, 102], [3, 1]) == [48, 80], "what the first does not need"
  assert _hold(40, [48, 102], [3, 1]) == [30, 10]


def test_a_room_without_space_is_only_for_what_belongs_there(data, monkeypatch) -> None:
  hall = _grey_room("hall", SPOTS, 120, "mecalux_pick_station")
  full = replace(hall, clear_headings=np.zeros_like(hall.clear_headings))
  monkeypatch.setattr(ScenePack, "load", staticmethod(lambda folder: full))
  with pytest.raises(ValueError, match="has space for table"):
    _make_env(data, [Table()], 2, "showroom").reset(seed=0)


def test_backgrounds_are_chosen_by_name() -> None:
  assert background_shares("showroom, rooms:3") == {"showroom": 1.0, "rooms": 3.0}
  with pytest.raises(ValueError, match="rooms, showroom"):
    background_shares("garage")
  with pytest.raises(ValueError, match="leave rooms out"):
    background_shares("rooms:0,showroom")


def test_rooms_for_testing_are_refused_in_every_background(data, monkeypatch) -> None:
  monkeypatch.setenv("PAL_PHOTOREAL_DATA", str(data))
  PackingCameraCfg(backgrounds="showroom").build()
  (data / "scans/test_rooms.txt").write_text("mecalux_showroom/hall\n")
  with pytest.raises(ValueError, match="kept for testing"):
    PackingCameraCfg(backgrounds="rooms,showroom").build()
  PackingCameraCfg(backgrounds="showroom", for_testing=True).build()
