"""The packing task from camera images: what the policy gets, and that it is true."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import mjlab
import numpy as np
import pytest
import torch
import tyro
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply, yaw_quat
from pal_mjlab.photoreal.backgrounds import background_shares, read_rooms
from pal_mjlab.photoreal.scene_pack import make_pack
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import CAMERA_TASK, task_name
from pal_mjlab.tasks.manipulation.packing.env_cfg import packing_camera_env_cfg
from pal_mjlab.tasks.manipulation.packing.evaluate import (
  EvaluateCfg,
  Film,
  judged_env_cfg,
  run_episodes,
)
from pal_mjlab.tasks.manipulation.packing.starts import KINDS, StartStates
from pal_mjlab.tasks.manipulation.rl.image_ppo import ImageRunner
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from photoreal_rooms import make_room
from PIL import Image
from test_eurobox import unpainted
from test_photoreal_encoder import WEIGHTS

needs_gpu = pytest.mark.skipif(
  not wp.is_cuda_available() or WEIGHTS is None or not STORED_CONTROLLERS.is_dir(),
  reason="needs a GPU, the weights of DINOv3 and pal_kangaroo_policies",
)
ROBOTS = 16


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
  """A made-up room, a list of it, and a small folder of textures."""
  folder = tmp_path_factory.mktemp("data")
  make_pack(make_room(), "room", "made up", "CC0", spots=2).save(folder / "room/pack")
  (folder / "training_rooms.txt").write_text("room/pack\n")
  (folder / "test_rooms.txt").write_text("")
  library = {
    "Wood_a": {"for": ["table", "box"], "metres": 0.8},
    "Cardboard_a": {"for": ["box"], "metres": 0.5},
    "Cardboard_b": {"for": ["box"], "metres": 0.5},
  }
  for number, name in enumerate(library):
    (folder / "textures" / name).mkdir(parents=True)
    colour = np.full((8, 8, 3), 80 + 50 * number, np.uint8)
    Image.fromarray(colour).save(folder / "textures" / name / "colour.png")
  (folder / "textures/library.json").write_text(json.dumps(library))
  return folder


def _make_env(
  data: Path,
  starts: str | None = None,
  delay: tuple[float, float] = (0.0, 0.0),
  delay_spread: float = 0.0,
) -> ManagerBasedRlEnv:
  cfg = packing_camera_env_cfg(
    [Table()],
    ROBOTS,
    {"table": starts} if starts else None,
    rooms=str(data / "training_rooms.txt"),
    textures=str(data / "textures"),
    backbone=str(WEIGHTS),
  )
  camera = cfg.scene.sensors[0]
  camera.delay, camera.delay_spread = delay, delay_spread
  with unpainted():
    return ManagerBasedRlEnv(cfg, "cuda:0")


@pytest.fixture(scope="module")
def env(data):
  env = _make_env(data)
  yield env
  env.close()


def _step(env: ManagerBasedRlEnv, waist: float = 0.0) -> dict[str, torch.Tensor]:
  action = torch.zeros((env.num_envs, 18), device=env.device)
  action[:, 0] = waist * (1 - 2 * (torch.arange(env.num_envs, device=env.device) % 2))
  return env.step(action)[0]


@needs_gpu
def test_the_groups_and_their_shapes(env) -> None:
  env.reset(seed=0)
  found = {name: (value.shape, value.dtype) for name, value in env.obs_buf.items()}

  assert found == {
    "own": ((ROBOTS, 118), torch.float32),
    "critic": ((ROBOTS, 171), torch.float32),
    "where": ((ROBOTS, 10), torch.float32),
    "patches": ((ROBOTS, 448, 384), torch.float16),
    "fresh": ((ROBOTS, 1), torch.bool),
    "in_view": ((ROBOTS, 1), torch.bool),
  }
  assert load_rl_cfg(CAMERA_TASK).obs_groups == {
    "actor": ("own",),
    "critic": ("critic",),
  }


@needs_gpu
def test_a_new_image_every_tenth_of_a_second_and_for_every_new_episode(env) -> None:
  env.reset(seed=0)
  assert env.obs_buf["fresh"].all()
  age = torch.zeros(ROBOTS, dtype=torch.long, device=env.device)
  env.episode_length_buf[3] = env.max_episode_length - 7
  for _ in range(23):
    fresh = _step(env)["fresh"][:, 0]
    age = torch.where(env.reset_buf, 0, age + 1)
    assert torch.equal(fresh, age % 5 == 0)
  assert age[3] == 23 - 7


@needs_gpu
def test_only_new_images_are_encoded(env) -> None:
  env.reset(seed=0)
  term = env.observation_manager.get_term_cfg("patches", "patches").func
  encoded, new = [], 0
  hook = term.encoder.register_forward_hook(lambda _, x, __: encoded.append(len(x[0])))
  env.episode_length_buf[:4] = env.max_episode_length - 3
  before = env.obs_buf["patches"].clone()
  for _ in range(12):
    seen = _step(env)
    fresh = seen["fresh"][:, 0]
    new += int(fresh.sum())
    assert torch.equal(seen["patches"][~fresh], before[~fresh])
    assert (seen["patches"][fresh] != before[fresh]).any(-1).any(-1).all()
    before = seen["patches"].clone()
  hook.remove()
  assert sum(encoded) == new

  rgb = env.scene["camera"].data.rgb
  assert (term.encoder(rgb).float() - before.float()).abs().max() < 0.2


def _delays(env: ManagerBasedRlEnv, steps: int = 60) -> torch.Tensor:
  """Seconds from when an image was drawn until it came in, (steps, robots), NaN where none
  did. Every image but the first of the episode counts."""
  camera, taken, delays = env.scene["camera"], {}, []
  for step in range(steps):
    if camera._drawn.any():
      images = wp.to_torch(camera._images).view(torch.uint8)
      taken[step] = images.view(*camera.data.rgb.shape[:3], 4)[..., :3].clone()
    late = torch.full((ROBOTS,), torch.nan, device=env.device)
    for when, images in taken.items():
      same = (images == camera.data.rgb).flatten(1).all(1)
      late[same & env.obs_buf["fresh"][:, 0]] = (step - when) * env.step_dt
    assert torch.equal(late.isfinite(), env.obs_buf["fresh"][:, 0])
    delays.append(late)
    _step(env, waist=1.0)
  assert (delays[0] == 0).all(), "the first is there at once"
  return torch.stack(delays[1:])


@needs_gpu
def test_images_come_in_late_by_a_time_of_each_robots_own(data) -> None:
  env = _make_env(data, delay=(0.06, 0.2), delay_spread=0.02)
  usual = []
  for seed in range(2):
    env.reset(seed=seed)
    delays = _delays(env)
    low, high = delays.nanquantile(0.0, 0), delays.nanquantile(1.0, 0)
    # They come in at the next control step, so up to 0.02 s after their delay.
    assert low.min() > 0.04 - 1e-4 and high.max() < 0.24 + 1e-4
    assert 0.01 < (high - low).max() < 0.06 + 1e-4
    usual.append(delays.nanmean(0))
    assert usual[-1].max() - usual[-1].min() > 0.07
  assert (usual[0] - usual[1]).abs().max() > 0.04, "every episode has its own"

  encoder = env.observation_manager.get_term_cfg("patches", "patches").func.encoder
  seen = encoder(env.scene["camera"].data.rgb).float()
  assert (seen - env.obs_buf["patches"].float()).abs().max() < 0.2
  env.close()


@needs_gpu
def test_the_actor_gets_no_true_state(env) -> None:
  """The box is moved while the image stays the same."""
  env.reset(seed=0)
  _step(env)
  names = ("own", "patches", "critic", "where")
  look = env.observation_manager.compute_group
  before = {name: look(name, peek=True).clone() for name in names}
  places = env.scene["box"].indexing.free_joint_q_adr
  env.sim.data.qpos[:, places[:2]] += 0.1
  env.sim.forward()

  after = {name: look(name, peek=True) for name in names}

  assert not look("fresh").any()
  for name in names:
    assert torch.equal(before[name], after[name]) == (name in ("own", "patches")), name


def _box_in_picture(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """Pixels, (n, 2) each, NaN where the box is out of sight or cut off by the picture's
  edge: where it is drawn, and where `where` says."""
  camera = env.scene["camera"]
  number = camera.camera_id
  drawn = wp.to_torch(camera.foreground.geom)
  shown = drawn == env.scene["box"].indexing.geom_ids[0]
  height, width = shown.shape[1:]
  rows, columns = torch.meshgrid(
    torch.arange(height, device=env.device) + 0.5,
    torch.arange(width, device=env.device) + 0.5,
    indexing="ij",
  )
  count = shown.sum((1, 2))
  middle = [(shown * axis).sum((1, 2)) / count for axis in (columns, rows)]
  edge = shown[:, 0].any(1) | shown[:, -1].any(1)
  edge |= shown[:, :, 0].any(1) | shown[:, :, -1].any(1)
  middle = torch.stack(middle, 1)
  middle[(count < 12) | edge | ~env.obs_buf["fresh"][:, 0]] = torch.nan

  base = env.scene["robot"].data
  place = quat_apply(yaw_quat(base.root_link_quat_w), env.obs_buf["where"][:, :3])
  place = place + base.root_link_pos_w
  data = env.sim.data
  way = (place - data.cam_xpos[:, number])[:, None] @ data.cam_xmat[:, number]
  x, y, z = way[:, 0].unbind(1)
  fovy = torch.deg2rad(env.sim.model.cam_fovy[:, number])
  focal = height / 2 / torch.tan(fovy / 2)
  named = torch.stack([width / 2 - focal * x / z, height / 2 + focal * y / z], 1)
  return middle, named


@needs_gpu
def test_the_box_is_where_the_policy_is_told(env) -> None:
  errors = []
  for seed in range(4):
    env.reset(seed=seed)
    # While the waist turns, one control step moves the picture by several pixels.
    for _ in range(11):
      drawn, named = _box_in_picture(env)
      errors.append((drawn - named).norm(dim=1))
      _step(env, waist=1.0)
  errors = torch.cat(errors)
  errors = errors[errors.isfinite()]
  assert len(errors) > 20
  assert errors.median() < 1.0
  assert errors.quantile(0.9) < 3.0


@needs_gpu
def test_the_log_knows_which_boxes_are_in_the_picture(env) -> None:
  known = 0
  for seed in range(4):
    env.reset(seed=seed)
    drawn, named = _box_in_picture(env)
    in_view = env.obs_buf["in_view"][:, 0]
    # The log knows only the usual camera. Each robot's is up to 3.5 degrees and 2 cm off,
    # which moves what is near the edge of the picture by up to 25 pixels.
    edge = named.new_tensor([212, 120])
    well_inside = ((named > 25) & (named < edge - 25)).all(1)
    assert in_view[drawn.isfinite().all(1) & well_inside].all()
    far = ((named < -25) | (named > edge + 25)).any(1)
    assert not in_view[far].any()
    known += int(far.sum())
  assert known > 5


@needs_gpu
def test_image_and_state_match_right_after_a_stored_start(env, data) -> None:
  env.reset(seed=7)
  for _ in range(30):
    _step(env, waist=1.0)
  kinds = 1 + torch.arange(ROBOTS, device=env.device) % 3
  everyone = torch.arange(ROBOTS, device=env.device)
  StartStates.capture(env, everyone, kinds).save(data / "starts.pt")
  other = _make_env(data, str(data / "starts.pt"))
  sampler = other.event_manager.get_term_cfg("starts").func
  errors, stored = [], 0
  other.reset(seed=0)
  for _ in range(12):
    other.episode_length_buf[:] = other.max_episode_length - 1
    _step(other, waist=1.0)
    assert other.reset_buf.all() and other.obs_buf["fresh"].all()
    drawn, named = _box_in_picture(other)
    which = sampler.kind > KINDS.index("real")
    stored += int(which.sum())
    errors.append((drawn - named).norm(dim=1)[which])
  other.close()
  errors = torch.cat(errors)
  errors = errors[errors.isfinite()]
  assert stored > 50 and len(errors) > 10
  assert errors.median() < 1.0
  assert errors.quantile(0.9) < 3.0


@needs_gpu
def test_boxes_are_cardboard_and_crates_blue(env) -> None:
  camera, look = env.scene["camera"], env.event_manager.get_term_cfg("look")
  names = env.sim.mj_model.material
  worn = look.params["materials"]
  boxes = [names(i).name for i in camera.find_materials(worn["box/paint"]).tolist()]
  assert boxes == ["photoreal_Cardboard_a", "photoreal_Cardboard_b"]
  for height in (120, 170, 240, 320):
    blues = camera.find_materials(worn[f"crate_{height}/plastic"])
    assert len(blues) > 1 and names(int(blues[0])).name.startswith(f"crate_{height}/")


@needs_gpu
def test_some_crates_have_a_label(env) -> None:
  env.reset(seed=3)
  shown = []
  for height in (120, 170, 240, 320):
    crate = env.scene[f"crate_{height}"]
    label = crate.indexing.geom_ids[crate.find_geoms("label")[0][0]]
    ahead = env.sim.model.geom_pos[:, label, 0]
    shown.append(ahead < env.sim.get_default_field("geom_pos")[label, 0] + 1e-4)
  shown = torch.stack(shown)
  assert (shown == shown[0]).all(), "one draw for all, as only one is in use"
  assert 0.3 < shown[0].float().mean() < 1


def _runner(env: ManagerBasedRlEnv, folder: Path | None = None) -> ImageRunner:
  agent = load_rl_cfg(CAMERA_TASK)
  agent.num_steps_per_env = 10
  log_dir = str(folder) if folder else None
  return ImageRunner(RslRlVecEnvWrapper(env), asdict(agent), log_dir, "cuda:0")


@needs_gpu
def test_a_policy_is_judged_without_its_memory_of_the_last_episode(
  env, monkeypatch, tmp_path
) -> None:
  policy = _runner(env).get_inference_policy("cuda:0")
  forgot, reset = [], policy.reset

  def forget(dones=None) -> None:
    forgot.append("everything" if dones is None else int(dones.sum()))
    reset(dones)

  monkeypatch.setattr(policy, "reset", forget)
  monkeypatch.setattr(env.cfg, "episode_length_s", 0.4)

  film = Film(env)

  episodes = run_episodes(env, policy, ROBOTS, seed=1, film=film)

  assert len(episodes) == ROBOTS
  film.save(tmp_path / "film.mp4", size=(180, 136))
  assert (tmp_path / "film.mp4").stat().st_size > 10_000
  assert forgot[0] == "everything" and sum(forgot[1:]) >= ROBOTS


@needs_gpu
def test_the_film_shows_what_the_camera_saw(env) -> None:
  env.reset(seed=0)
  film = Film(env)
  running = torch.ones(ROBOTS, dtype=torch.bool, device=env.device)
  shown = []
  for step in range(16):
    film.take(env, running)
    shown.append(env.scene["camera"].data.rgb.cpu().numpy())
    _step(env, waist=1.0)
    running[5] = step < 6

  assert film._picture_of_frame == [0, 0, 0, 1, 1, 2, 2, 2]
  assert np.array_equal(film._pictures[2][4], shown[10][4])
  assert not np.array_equal(shown[5][5], shown[10][5])
  assert np.array_equal(film._pictures[2][5], shown[5][5]), "its episode was over"


@needs_gpu
def test_it_trains_and_saves(env, tmp_path, capsys) -> None:
  # The last one with this environment: training leaves tensors of inference mode in it.
  runner = _runner(env, tmp_path)

  runner.learn(2)
  runner.save(str(tmp_path / "model.pt"))

  assert "WARN" not in capsys.readouterr().out
  assert list(tmp_path.glob("*.onnx"))
  weights = runner.alg.actor.state_dict()
  assert all(value.isfinite().all() for value in weights.values())
  assert not any("encoder" in name for name in weights), "the backbone is not saved"


def test_rooms_kept_for_testing_are_refused_in_training(tmp_path) -> None:
  (tmp_path / "test_rooms.txt").write_text("garage/pack_low\n")
  (tmp_path / "all.txt").write_text("\nattic/pack_low\ngarage/pack_other\n")
  (tmp_path / "good.txt").write_text("attic/pack_low\n")

  assert read_rooms(tmp_path / "good.txt") == (str(tmp_path / "attic/pack_low"),)
  with pytest.raises(ValueError, match="garage"):
    read_rooms(tmp_path / "all.txt")
  assert len(read_rooms(tmp_path / "all.txt", for_testing=True)) == 2
  (tmp_path / "test_rooms.txt").unlink()
  with pytest.raises(ValueError, match="test_rooms.txt"):
    read_rooms(tmp_path / "good.txt")
  assert len(read_rooms(tmp_path / "good.txt", for_testing=True)) == 1
  assert not load_env_cfg(CAMERA_TASK).scene.sensors[0].for_testing
  assert load_env_cfg(CAMERA_TASK, play=True).scene.sensors[0].for_testing


def test_folders_come_from_the_command_line_or_the_environment(monkeypatch) -> None:
  cfg = tyro.cli(
    TrainConfig,
    args=[
      *("--env.scene.sensors.0.rooms", "there/rooms.txt"),
      *("--env.scene.sensors.0.textures", "there/textures"),
      *("--env.observations.patches.terms.patches.params.backbone", "there/dino"),
      *("--env.events.starts.params.library", "there/starts.pt"),
    ],
    default=TrainConfig.from_task(CAMERA_TASK),
    config=mjlab.TYRO_FLAGS,
  )
  camera = cfg.env.scene.sensors[0]
  assert camera.name == "camera"
  assert (camera.rooms, camera.textures) == ("there/rooms.txt", "there/textures")
  patches = cfg.env.observations["patches"].terms["patches"]
  assert patches.params["backbone"] == "there/dino"

  camera = load_env_cfg(CAMERA_TASK).scene.sensors[0]
  monkeypatch.delenv("PAL_PHOTOREAL_DATA", raising=False)
  with pytest.raises(ValueError, match="PAL_PHOTOREAL_DATA"):
    camera.build()


def test_every_combination_can_be_asked_for() -> None:
  """The commands of scenarios/README.md."""

  def parsed(title: str, *args: str) -> TrainConfig:
    default = TrainConfig.from_task(task_name("Camera", title))
    args = [f"--env.{arg}" if arg[0].isalpha() and "." in arg else arg for arg in args]
    return tyro.cli(TrainConfig, args=args, default=default, config=mjlab.TYRO_FLAGS)

  behind = "scene.sensors.0.backgrounds"
  assert parsed("").env.scene.sensors[0].backgrounds == "rooms:3,showroom:1"
  assert parsed("", behind, "showroom").env.scene.sensors[0].backgrounds == "showroom"
  cfg = parsed("PickingStation", behind, "rooms,showroom").env
  assert cfg.scene.sensors[0].backgrounds == "rooms,showroom"
  cfg = parsed("Library", "events.scenarios.params.shares.table", "2").env
  assert cfg.events["scenarios"].params["shares"] == {"table": 2, "picking_station": 1}
  shares = background_shares(cfg.scene.sensors[0].backgrounds)
  assert shares == {"rooms": 3, "showroom": 1}
  for title, term in (
    ("PickingStation", "scene"),
    ("Library", "scene_picking_station"),
  ):
    cfg = parsed(title, f"events.{term}.params.ranges.platform", "(0.2,0.5)").env
    assert cfg.events[term].params["ranges"].platform == (0.2, 0.5)


def test_a_policy_is_judged_in_the_scanned_rooms_unless_asked() -> None:
  """As it always was, so that results can be compared."""
  usual = EvaluateCfg(Path("model.pt"), task=CAMERA_TASK)
  camera = judged_env_cfg(usual).scene.sensors[0]
  assert (camera.backgrounds, camera.rooms) == ("rooms", "")
  asked = replace(usual, backgrounds="showroom")
  assert judged_env_cfg(asked).scene.sensors[0].backgrounds == "showroom"


def test_it_learns_to_see_in_passes_of_its_own() -> None:
  assert load_rl_cfg(CAMERA_TASK).algorithm.seeing_passes == 2


def test_the_rest_is_the_task_with_the_true_state() -> None:
  seen, true = (
    load_env_cfg(CAMERA_TASK),
    load_env_cfg("Mjlab-Packing-State-Pal-Kangaroo"),
  )
  assert seen.rewards == true.rewards
  assert seen.terminations == true.terminations
  assert seen.actions == true.actions
  assert seen.episode_length_s == true.episode_length_s
  assert math.isclose(seen.scene.sensors[0].period, 0.1)
  assert list(true.events) == [name for name in seen.events if name in true.events]
