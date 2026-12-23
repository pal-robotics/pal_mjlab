"""Every environment is different, and only in what it should be."""

from dataclasses import fields, replace
from pathlib import Path

import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from pal_mjlab.photoreal.camera_model import CameraModel
from pal_mjlab.photoreal.demo_env import demo_env_cfg
from pal_mjlab.photoreal.demo_scene import CLUTTER, OBJECT_MASS, TABLE_EDGE
from pal_mjlab.photoreal.dice import EnvDice
from pal_mjlab.photoreal.randomize import (
  UNCHANGED,
  VARIED,
  black_body,
  randomize_look,
  white_balance,
)
from pal_mjlab.photoreal.scene_pack import make_pack
from pal_mjlab.photoreal.sensor import randomize_room
from photoreal_rooms import make_room
from test_photoreal_sensor import _make_env, _make_library, _step

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

DEVICE = "cuda:0"


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
  path = tmp_path_factory.mktemp("packs") / "room"
  make_pack(make_room(), "room", "made up", "CC0", spots=4).save(path)
  return path


def _look_env(folder: Path, num_envs: int) -> ManagerBasedRlEnv:
  """The scene of the sensor's tests, a ball under a flying head."""
  look = _look_event()
  return _make_env(folder, num_envs, foreground=None, ball=True, room=False, look=look)


def _look_event(ranges=UNCHANGED) -> EventTermCfg:
  params = {"sensor_name": "camera", "ranges": ranges, "materials": {"ball/matt": ""}}
  return EventTermCfg(func=randomize_look, mode="reset", params=params)


def _film(env, ranges) -> torch.Tensor:
  """The images just after a reset, while the head turns, always with the same dice."""
  camera = env.scene["camera"]
  camera.dice = EnvDice(env.num_envs, DEVICE, 0)
  camera.model = CameraModel(env.num_envs, DEVICE)
  env.event_manager.get_term_cfg("look").params["ranges"] = ranges
  env.reset()
  turning = torch.tensor([[0, 0, 0, 0, 0, 1.0]], device=DEVICE).repeat(env.num_envs, 1)
  env.scene["robot"].write_root_link_velocity_to_sim(turning)
  env.sim.forward()
  _step(env)
  return _step(env)


@pytest.fixture(scope="module")
def look_env(folder) -> ManagerBasedRlEnv:
  return _look_env(folder, 4)


def test_switched_off_only_the_room_changes(folder, look_env) -> None:
  changed = _film(look_env, UNCHANGED)
  look_env.event_manager.get_term_cfg("look").func = lambda env, ids, **_: (
    randomize_room(env, ids, "camera")
  )
  alone = _film(look_env, UNCHANGED)
  look_env.event_manager.get_term_cfg("look").func = randomize_look

  assert torch.equal(changed, alone)
  assert changed.float().std() > 10


@pytest.mark.parametrize(
  "name", [f.name for f in fields(VARIED) if f.name not in ("colour", "materials")]
)
def test_each_quantity_changes_every_image(look_env, name) -> None:
  limits = getattr(VARIED, name)
  if name == "own_colour":
    limits = (0.6, 0.9)  # the ball is as white as can be
  before = _film(look_env, UNCHANGED)
  after = _film(look_env, replace(UNCHANGED, **{name: limits}))

  assert (before != after).flatten(1).any(1).all()


def test_only_what_is_reset_changes(look_env) -> None:
  _film(look_env, VARIED)
  camera, model = look_env.scene["camera"], look_env.sim.model
  here = camera.camera_id

  def state() -> list[torch.Tensor]:
    look, drawn = camera.model, camera.foreground
    names = ("automatic", "exposure_bias", "white_balance", "noise", "blur")
    names += ("exposure_time", "tone")
    found = [getattr(look, name) for name in names]
    found += [wp.to_torch(drawn._model.mat_rgba), model.cam_pos[:, here]]
    found += [model.cam_quat[:, here], model.cam_fovy[:, here]]
    found += [wp.to_torch(getattr(camera.rooms, n)) for n in ("spot", "yaw", "towards")]
    return [
      each.clone().flatten(1) if each.ndim > 1 else each.clone() for each in found
    ]

  before = state()
  look_env.reset(env_ids=torch.tensor([1], device=DEVICE))
  _step(look_env)
  _step(look_env)
  for a, b in zip(before, state(), strict=True):
    assert torch.equal(a[[0, 2, 3]], b[[0, 2, 3]])
  assert not torch.equal(before[1][1], state()[1][1])


def test_resetting_one_leaves_the_exposure_of_the_others(look_env) -> None:
  _film(look_env, VARIED)  # its last step drew everyone
  camera, others = look_env.scene["camera"], [0, 2, 3]
  if not camera._drawn.all():
    _step(look_env)
  assert camera._drawn.all()
  before = camera.data.rgb.clone()
  look_env.reset(env_ids=torch.tensor([1], device=DEVICE))

  assert torch.equal(before[others], camera.data.rgb[others])


def test_materials_can_be_left_alone(folder, tmp_path) -> None:
  _make_library(tmp_path)
  event = _look_event()
  event.params["materials"] = {"ball/matt": "table"}
  env = _make_env(
    folder,
    4,
    foreground=None,
    ball=True,
    room=False,
    look=event,
    textures=str(tmp_path),
  )
  chosen = _film(env, replace(UNCHANGED, materials=True))
  alone = _film(env, UNCHANGED)
  event.params["materials"] = {}
  env.event_manager.get_term_cfg("look").params["materials"] = {}
  nothing = _film(env, UNCHANGED)

  assert torch.equal(alone, nothing)
  assert (chosen != alone).flatten(1).any(1).all()


def test_the_main_light_can_be_off(look_env) -> None:
  dark = _film(look_env, replace(UNCHANGED, light_strength=(0, 0)))

  assert (look_env.scene["camera"]._strength == 0).all()
  assert (dark != _film(look_env, UNCHANGED)).any()


def test_a_range_in_stops_cannot_start_at_nothing(look_env) -> None:
  with pytest.raises(ValueError, match="above 0"):
    _film(look_env, replace(UNCHANGED, light_strength=(0, 1)))


def test_an_environment_does_not_depend_on_how_many_there_are(folder, look_env) -> None:
  few, many = _film(look_env, VARIED), _film(_look_env(folder, 9), VARIED)

  # Environments stand elsewhere in the world then, which rounds a few pixels differently.
  apart = (few.int() - many[:4].int()).abs()
  assert apart.max() <= 1 and (apart > 0).float().mean() < 0.001
  assert (many[4:] != many[3]).flatten(1).any(1).all()


def test_dice() -> None:
  dice, ids = EnvDice(1000, DEVICE, 7), torch.arange(1000, device=DEVICE)
  first, second = dice.roll(ids, 8), dice.roll(ids, 8)

  assert first.min() >= 0 and first.max() < 1
  assert first.mean().item() == pytest.approx(0.5, abs=0.02)
  together = torch.cat([first, second], 1).T
  apart = torch.corrcoef(together) - torch.eye(16, device=DEVICE)
  assert apart.abs().max() < 0.15
  assert torch.equal(EnvDice(5, DEVICE, 7).roll(ids[2:4], 8), first[2:4])


def test_unknown_material_is_an_error(look_env) -> None:
  with pytest.raises(ValueError, match="'table'.*ball/matt"):
    look_env.scene["camera"].find_materials("table")


def test_white_balance_turns_warm_light_white() -> None:
  kelvin = torch.tensor([3500.0, 5000.0, 7500.0])
  warm, same, cold = white_balance(kelvin).tolist()

  assert same == pytest.approx([1, 1, 1])
  assert warm[0] < 0.85 and warm[2] > 1.4 and cold[0] > 1.1 and cold[2] < 0.85
  # Daylight at 6,500 K is about what sRGB calls white.
  assert black_body(torch.tensor([6500.0]))[0].tolist() == pytest.approx(
    [1] * 3, abs=0.1
  )


def test_every_table_is_set_properly(folder) -> None:
  cfg = demo_env_cfg(64, (str(folder),), episode_length_s=10.0)
  env = ManagerBasedRlEnv(cfg, DEVICE)
  env.reset()
  model, data, scene = env.sim.model, env.sim.data, env.scene
  origins = scene.env_origins
  parts = scene["table"].indexing.geom_ids
  size, place = model.geom_size[:, parts], data.geom_xpos[:, parts] - origins[:, None]
  height = place[:, 0, 2] + size[:, 0, 2]

  assert height.min() < 0.7 and height.max() > 0.9
  assert (
    place[:, 1:, 2] - size[:, 1:, 2]
  ).abs().max() < 1e-5  # legs stand on the floor
  assert (
    place[:, 1:, 2] + size[:, 1:, 2] - place[:, :1, 2] + size[:, :1, 2]
  ).abs().max() < 1e-5

  box = scene["box"]
  half = model.geom_size[:, box.indexing.geom_ids[0]]
  middle = box.data.root_link_pos_w - origins
  assert (middle[:, 2] - half[:, 2] - height).abs().max() < 1e-4
  assert half.min() >= 0.025 and half.max() <= 0.15 and half.std(0).min() > 0.02
  reach = half[:, :2].norm(dim=1)
  assert (middle[:, 0] - reach).min() > TABLE_EDGE - 1e-4
  x, y, z = half.unbind(1)
  inertia = OBJECT_MASS / 3 * torch.stack([y**2 + z**2, x**2 + z**2, x**2 + y**2], 1)
  assert torch.allclose(model.body_inertia[:, box.indexing.body_ids[0]], inertia)

  where = torch.stack(
    [scene[name].data.root_link_pos_w - origins for name in CLUTTER], 1
  )
  on_table = where[..., 0] > 0
  assert set(on_table.sum(1).tolist()) == {0, 1, 2, 3, 4}
  assert where[..., 0][~on_table].max() < -20
  gap = (where[..., :2] - middle[:, None, :2]).norm(dim=2) - reach[:, None]
  assert gap[on_table].min() > 0

  action = torch.zeros((64, env.action_manager.total_action_dim), device=DEVICE)
  for step in range(100):
    images = env.step(action)[0]["camera"]
    if step == 50:
      env.reset(env_ids=torch.arange(0, 64, 2, device=DEVICE))
  assert torch.isfinite(images).all() and torch.isfinite(data.qpos).all()
  assert images.flatten(1).std(1).min() > 0.02
  assert (scene["robot"].data.root_link_pos_w[:, 2]).min() > 0.6  # it still stands
  # So do the boxes that were not replaced, unless a gripper came down on them.
  still = scene["box"].data.root_link_pos_w - origins
  assert ((still[:, 2] - half[:, 2] - height)[1::2].abs() < 0.01).float().mean() > 0.9
