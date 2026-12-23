"""The photoreal camera inside mjlab scenes and environments."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_root_state_uniform, reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.sim.sim import Simulation
from mjlab.tasks.manipulation.mdp.observations import camera_rgb
from mjlab.terrains import TerrainEntityCfg
from pal_mjlab.photoreal.camera_mount import TORSO_D435I, CameraMount
from pal_mjlab.photoreal.look import LookCfg, look
from pal_mjlab.photoreal.randomize import randomize_look
from pal_mjlab.photoreal.scene_pack import HEADINGS, find_floor, find_spots, make_pack
from pal_mjlab.photoreal.sensor import PhotorealCameraCfg, randomize_room
from photoreal_rooms import make_room
from PIL import Image
from scipy.spatial.transform import Rotation

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

DEVICE = "cuda:0"
# Looks along +x and 30 degrees down, like the camera on the torso.
MOUNT = CameraMount(
  "head_camera", "robot/head", (0, 0, 0), (0.61237, 0.35355, -0.35355, -0.61237), 42.5
)
HEAD = (0.1, 0.05, 1.385)


class NoForeground:
  """Draws nothing, and remembers how it was asked to turn the light."""

  def __init__(self, mj_model, model, data, mount, lights) -> None:
    shape = (data.nworld, mount.height, mount.width)
    self.linear = wp.zeros(shape, dtype=wp.vec3, device=DEVICE)
    self.coverage = wp.zeros(shape, dtype=wp.float32, device=DEVICE)
    self.distance = wp.full(shape, wp.inf, dtype=wp.float32, device=DEVICE)
    self.indirect = wp.zeros(shape, dtype=wp.vec3h, device=DEVICE)
    self.normal = wp.zeros(shape, dtype=wp.vec3h, device=DEVICE)
    self.geom = wp.full(shape, -1, dtype=wp.int32, device=DEVICE)

  def set_environment(self, env_ids, index, yaw, strength, towards) -> None:
    pass

  def set_materials(self, env_ids, changed, like, tint) -> None:
    pass

  def draw(self, chosen) -> None:
    pass

  def close(self) -> None:
    pass


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
  path = tmp_path_factory.mktemp("packs") / "room"
  make_pack(make_room(), "room", "made up", "CC0", spots=4).save(path)
  return path


def _head_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  head = spec.worldbody.add_body(name="head")
  head.add_freejoint()
  head.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], mass=1)
  return spec


def _ball_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  spec.add_material(name="matt", rgba=[1, 1, 1, 1], roughness=1, metallic=0, specular=0)
  ball = spec.worldbody.add_body(name="ball")
  ball.add_geom(
    type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.2, 0, 0], mass=1, material="matt"
  )
  return spec


def _make_env(
  folder: Path,
  num_envs: int,
  foreground=NoForeground,
  ball=False,
  room=True,
  turned=False,
  look=None,
  textures="",
  more=None,
  **events,
):
  """A head that floats at camera height, 50 Hz control over 200 Hz physics."""
  entities = {
    "robot": EntityCfg(
      spec_fn=_head_spec, init_state=EntityCfg.InitialStateCfg(pos=HEAD)
    )
  }
  if ball:
    entities["ball"] = EntityCfg(
      spec_fn=_ball_spec, init_state=EntityCfg.InitialStateCfg(pos=(1.1, 0.05, 0.85))
    )
  entities.update(more or {})
  camera = PhotorealCameraCfg(
    name="camera",
    mount=MOUNT,
    packs=(str(folder),),
    foreground=foreground,
    textures=textures,
  )
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs,
      env_spacing=20.0,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities=entities,
      sensors=(camera,),
    ),
    observations={
      "camera": ObservationGroupCfg(
        terms={
          "rgb": ObservationTermCfg(func=camera_rgb, params={"sensor_name": "camera"})
        }
      )
    },
    events={
      "pose": EventTermCfg(func=reset_scene_to_default, mode="reset"),
      "room": EventTermCfg(
        func=randomize_room, mode="reset", params={"sensor_name": "camera"}
      ),
    },
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, gravity=(0, 0, 0))),
    decimation=4,
    episode_length_s=1000.0,
  )
  if not room:
    del cfg.events["room"]
  if look is not None:
    cfg.events["look"] = look
  cfg.events.update(events)
  if turned:  # after the room was chosen, as another task may do it
    anywhere = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-np.pi, np.pi)}
    cfg.events["turn"] = EventTermCfg(
      func=reset_root_state_uniform,
      mode="reset",
      params={"pose_range": anywhere, "velocity_range": {}},
    )
  return ManagerBasedRlEnv(cfg=cfg, device=DEVICE)


def _drift(env: ManagerBasedRlEnv, speed: float = 0.5) -> None:
  velocity = torch.zeros((env.num_envs, 6), device=DEVICE)
  velocity[:, 1] = speed
  env.scene["robot"].write_root_link_velocity_to_sim(velocity)


def _step(env: ManagerBasedRlEnv) -> torch.Tensor:
  env.step(torch.zeros((env.num_envs, 0), device=DEVICE))
  return env.scene["camera"].data.rgb.clone()


def _changed(a: torch.Tensor, b: torch.Tensor) -> list[bool]:
  return (a != b).flatten(1).any(1).tolist()


def test_camera_rgb_reads_it(folder) -> None:
  env = _make_env(folder, 4)
  for _ in range(2):
    image = env.reset()[0]["camera"]
    assert image.shape == (4, 3, 120, 212)
    assert 0.05 < image.mean() < 0.95 and (image.flatten(1).std(1) > 0.05).all()


def test_forgetting_the_reset_event_is_an_error(folder) -> None:
  env = _make_env(folder, 1, room=False)
  with pytest.raises(RuntimeError, match="randomize_room"):
    env.reset()


def test_new_image_every_second_step(folder) -> None:
  env = _make_env(folder, 2)
  env.reset()
  _drift(env)
  last, changed_at = torch.zeros_like(env.scene["camera"].data.rgb), []
  for step in range(8):
    image = env.scene["camera"].data.rgb.clone() if step == 0 else _step(env)
    if all(_changed(image, last)):
      changed_at.append(step)
    last = image

  assert changed_at == [0, 2, 4, 6]


def test_robots_can_be_out_of_step(folder) -> None:
  env = _make_env(folder, 4)
  env.reset()
  _drift(env)
  image = _step(env)
  # Half of the time to the next image, which is two steps, is over for two of them.
  env.scene["camera"].spread(torch.tensor([0.0, 0.5, 0.0, 0.5], device=DEVICE))

  drawn = []
  for _ in range(4):
    last, image = image, _step(env)
    drawn.append(_changed(last, image))

  assert drawn == 2 * [[False, True, False, True], [True, False, True, False]]


def test_reset_changes_only_that_environment(folder) -> None:
  env = _make_env(folder, 3)
  env.reset()
  _drift(env)
  before = _step(env)  # one step after an image: nobody is due
  env.reset(env_ids=torch.tensor([1], device=DEVICE))
  after = env.scene["camera"].data.rgb.clone()
  assert _changed(before, after) == [False, True, False]

  # The others keep their rhythm, and the one that was reset starts its own.
  _drift(env)  # the reset stopped it
  second = _step(env)
  assert _changed(after, second) == [True, False, True]
  assert _changed(second, _step(env)) == [False, True, False]


def _draw_only(camera, robots: list[int]) -> torch.Tensor:
  """These robots' images again, at the same moment, on top of black ones."""
  camera._images.zero_()
  camera._age[:] = 0.0
  camera._age[robots] = torch.inf
  return camera._compute_data().rgb.clone()


def test_an_image_is_the_same_whoever_is_drawn_with_it(folder) -> None:
  pytest.importorskip("raywarp")
  seen = {"sensor_name": "camera"}
  varied = EventTermCfg(func=randomize_look, mode="reset", params=seen)
  env = _make_env(folder, 12, foreground=None, ball=True, look=varied, turned=True)
  env.reset(seed=0)
  camera = env.scene["camera"]
  together = camera.data.rgb.clone()

  for robots in ([7], [11, 2, 5]):
    alone = _draw_only(camera, robots)
    others = [i for i in range(12) if i not in robots]
    assert (alone[others] == 0).all()
    assert (alone[robots].int() - together[robots].int()).abs().max() <= 1


def test_few_images_cost_little(folder) -> None:
  # In training robots start again at almost every step, and need an image at once.
  env = _make_env(folder, 16)
  env.reset(seed=0)
  camera = env.scene["camera"]

  def launches(robots: list[int]) -> int:
    _draw_only(camera, robots)
    wp.timing_begin(cuda_filter=wp.TIMING_KERNEL)
    _draw_only(camera, robots)
    return len(wp.timing_end(synchronize=True))

  one, everyone = launches([3]), launches(list(range(16)))
  assert one < 45
  assert one < everyone / 3


def test_reading_twice_shows_the_newest_pose(folder) -> None:
  # Rewards read before mjlab's last forward(), observations after it.
  env = _make_env(folder, 2)
  env.reset()
  camera, robot = env.scene["camera"], env.scene["robot"]
  first = camera.data.rgb.clone()
  env.sim.forward()
  assert torch.equal(camera.data.rgb, first)

  pose = robot.data.root_link_pose_w.clone()
  pose[1, 1] += 0.1
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  assert _changed(first, camera.data.rgb) == [False, True]


def test_field_of_view_changed_after_the_first_image(folder) -> None:
  env = _make_env(folder, 2)
  env.reset()
  before = env.scene["camera"].data.rgb.clone()
  env.sim.expand_model_fields(("cam_fovy",))
  env.sim.model.cam_fovy[1] = 30.0
  _step(env)

  assert _changed(before, _step(env)) == [False, True]


def test_robot_and_room_zoom_together(folder) -> None:
  # raywarp keeps its own cameras: they have to follow mjlab's new arrays as well.
  pytest.importorskip("raywarp")
  env = _make_env(folder, 2, foreground=None, ball=True)
  env.reset()
  coverage = env.scene["camera"].foreground.coverage
  before = coverage.numpy().sum((1, 2))
  env.sim.expand_model_fields(("cam_fovy",))
  env.sim.model.cam_fovy[1] = 30.0
  _step(env)
  _step(env)
  after = coverage.numpy().sum((1, 2))
  zoom = (np.tan(np.radians(MOUNT.fovy / 2)) / np.tan(np.radians(15))) ** 2

  assert after[0] == pytest.approx(before[0], rel=0.01)
  assert after[1] == pytest.approx(before[1] * zoom, rel=0.05)


@pytest.mark.parametrize("turned", [False, True])
def test_camera_stands_on_its_spot_and_looks_where_it_is_clear(folder, turned) -> None:
  env = _make_env(folder, 100, turned=turned)
  camera = env.scene["camera"]
  spots, offsets = [], []
  for _ in range(3):
    env.reset()
    spot = wp.to_torch(camera.rooms.spot).long()
    pose = env.sim.data.cam_xpos[:, camera.camera_id]
    ahead = -env.sim.data.cam_xmat[:, camera.camera_id, :, 2]
    in_world = torch.atan2(ahead[:, 1], ahead[:, 0])
    heading = (in_world + wp.to_torch(camera.rooms.yaw)) * HEADINGS / (2 * torch.pi)
    place = pose - wp.to_torch(camera.rooms.origin)

    assert camera.pool.clear_headings[spot, heading.round().long() % HEADINGS].all()
    assert place[:, :2].abs().max() < 1e-3
    assert place[:, 2].cpu().numpy() == pytest.approx(HEAD[2], abs=1e-3)
    spots.append(spot.clone())
    offsets.append((heading - heading.round()).abs())
  assert torch.cat(spots).unique().tolist() == [0, 1, 2, 3]
  assert torch.cat(offsets).max() > 0.3  # not only the 24 headings
  assert env.scene.env_origins.abs().max() > 5


def test_light_and_room_turn_together(tmp_path) -> None:
  pytest.importorskip("raywarp")
  splats = make_room(furniture=False)
  # Bright on one side of where the camera will stand, dark on the other.
  spot, _ = find_spots(splats, find_floor(splats), HEAD[2], 1)
  # Not white, or half the room would be a lamp and overexpose the ball.
  splats.rgba[:, :3] = np.where(splats.position[:, :1] > spot[0, 0], 0.7, 0.05)
  make_pack(splats, "half", "made up", "CC0", spots=1).save(tmp_path / "half")
  env = _make_env(tmp_path / "half", 2, foreground=None, ball=True)
  env.reset()
  camera = env.scene["camera"]
  both = torch.arange(2, device=DEVICE)
  camera.place(both, 0 * both, torch.tensor([-0.5, 0.5], device=DEVICE) * torch.pi)
  camera.reset()
  image = camera.data.rgb.float().mean(-1).cpu().numpy()
  coverage = camera.foreground.coverage.numpy()
  column = np.arange(MOUNT.width)

  def brighter_right(i: int, part: np.ndarray) -> float:
    """How much brighter a part of the image is on the right of the ball's centre."""
    centre = (coverage[i] * column).sum() / coverage[i].sum()
    right, left = part & (column > centre + 5), part & (column < centre - 5)
    return float(image[i][right].mean() - image[i][left].mean())

  for i in range(2):
    ball, room = coverage[i] > 0.99, coverage[i] == 0
    assert ball.sum() > 500
    assert abs(brighter_right(i, room)) > 40
    assert abs(brighter_right(i, ball)) > 20
    assert (brighter_right(i, room) > 0) == (brighter_right(i, ball) > 0)
  assert (brighter_right(0, room) > 0) != (brighter_right(1, room) > 0)


def test_swapped_rooms_look_as_if_they_had_always_been_there(folder, tmp_path) -> None:
  pytest.importorskip("raywarp")
  bare = tmp_path / "bare"
  make_pack(make_room(furniture=False), "bare", "made up", "CC0", spots=3).save(bare)

  def film(env) -> torch.Tensor:
    env.reset()
    ids = torch.arange(2, device=DEVICE)
    env.scene["camera"].place(ids, ids, 1.0 * ids)
    env.scene["camera"].reset()
    return env.scene["camera"].data.rgb.clone()

  fresh = film(_make_env(bare, 2, foreground=None, ball=True))
  env = _make_env(folder, 2, foreground=None, ball=True)
  before = film(env)
  env.scene["camera"].swap([bare])
  with pytest.raises(RuntimeError, match="without a room"):
    env.scene["camera"].reset()
    env.scene["camera"].data  # noqa: B018
  assert env.scene["camera"].pool.num_spots == 3
  after = film(env)

  assert torch.equal(after, fresh) and not torch.equal(before, fresh)


def _make_library(folder: Path) -> None:
  """Three black materials."""
  library = {"_source": "made up"}
  for name, uses in {
    "oak": ["table"],
    "card": ["box"],
    "pine": ["table", "box"],
  }.items():
    (folder / name).mkdir()
    colour = np.zeros((8, 8, 3), np.uint8)
    Image.fromarray(colour).save(folder / name / "colour.png")
    library[name] = {"for": uses, "metres": 1.0}
  (folder / "library.json").write_text(json.dumps(library))


def test_draws_on_the_gpu_that_it_was_given(folder) -> None:
  pytest.importorskip("raywarp")
  env = _make_env(folder, 2, foreground=None, ball=True)
  env.reset()
  camera = env.scene["camera"]
  before = camera.data.rgb.clone()
  camera.reset()
  with wp.ScopedDevice("cpu"):  # as on the second of several GPUs
    again = camera.data.rgb.clone()

  assert torch.equal(before, again)


def test_materials_are_listed_by_use(folder, tmp_path) -> None:
  _make_library(tmp_path)
  camera = PhotorealCameraCfg(
    name="camera", mount=MOUNT, packs=(str(folder),), textures=str(tmp_path)
  )
  robot = EntityCfg(spec_fn=_head_spec)
  scene = Scene(
    SceneCfg(num_envs=1, entities={"robot": robot}, sensors=(camera,)), DEVICE
  )
  sim = Simulation(1, SimulationCfg(), scene.compile(), DEVICE)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  names = {
    use: [sim.mj_model.material(int(i)).name.removeprefix("photoreal_") for i in ids]
    for use, ids in scene["camera"].materials.items()
  }

  assert names == {"table": ["oak", "pine"], "box": ["card", "pine"]}


def test_look_draws_a_grid_of_environments(folder) -> None:
  cfg = LookCfg((folder,), folder / "grid.png", varied=False, rows=1, columns=2)
  grid = look(cfg)
  height, width = TORSO_D435I.height, TORSO_D435I.width

  assert grid.shape == (height, 2 * width, 3) and grid.dtype == np.uint8
  left, right = grid[:, :width].astype(int), grid[:, width:].astype(int)
  assert np.abs(left[:40] - right[:40]).mean() > 2  # another part of the room
  # At the bottom both see their own table, in slightly different light.
  assert np.abs(left[-15:, 60:150] - right[-15:, 60:150]).max() < 60


def _pixels_after(env, points: np.ndarray, dt: float) -> np.ndarray:
  """Where points of the world, (h, w, 3), are in the image after the head moved on."""
  data, model = env.sim.data, env.sim.mj_model
  k = env.scene["camera"].camera_id
  velocity = env.scene["robot"].data.root_link_vel_w[0].double().cpu().numpy()
  head = env.scene["robot"].data.root_link_pos_w[0].double().cpu().numpy()
  eye = data.cam_xpos[0, k].double().cpu().numpy()
  axes = data.cam_xmat[0, k].double().cpu().numpy()
  turn = Rotation.from_rotvec(velocity[3:] * dt).as_matrix()
  eye = head + velocity[:3] * dt + turn @ (eye - head)
  seen = (points - eye) @ (turn @ axes)
  focal = 0.5 * MOUNT.height / np.tan(0.5 * np.radians(model.cam_fovy[k]))
  return focal * np.stack([seen[..., 0], -seen[..., 1]], -1) / -seen[..., 2:]


def test_pixels_move_as_the_head_and_the_ball_do(folder) -> None:
  pytest.importorskip("raywarp")
  env = _make_env(folder, 1, foreground=None, ball=True)
  env.reset()
  camera = env.scene["camera"]
  camera.model.exposure_time[:] = 0.01
  _step(env)
  assert np.abs(camera.velocity.numpy()).max() < 1e-3  # nothing moves yet

  moving = torch.tensor([[0.3, -0.2, 0.1, 0.2, -0.3, 0.5]], device=DEVICE)
  env.scene["robot"].write_root_link_velocity_to_sim(moving)
  env.sim.forward()
  for _ in range(2):
    _step(env)
  drawn, k = camera.foreground, camera.camera_id
  ball = drawn.coverage.numpy()[0] == 1
  room = drawn.coverage.numpy()[0] == 0
  distance = np.where(ball, drawn.distance.numpy()[0], camera.room_distance.numpy()[0])
  y, x = np.mgrid[: MOUNT.height, : MOUNT.width] + 0.5
  pixel = np.tan(0.5 * np.radians(MOUNT.fovy)) / (0.5 * MOUNT.height)
  rays = np.stack(
    [x - 0.5 * MOUNT.width, 0.5 * MOUNT.height - y, 0 * x - 1 / pixel], -1
  )
  rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
  axes = env.sim.data.cam_xmat[0, k].double().cpu().numpy()
  eye = env.sim.data.cam_xpos[0, k].double().cpu().numpy()
  points = eye + distance[..., None] * (rays @ axes.T)
  dt = 1e-4
  expected = (_pixels_after(env, points, dt) - _pixels_after(env, points, 0)) / dt
  velocity = camera.velocity.numpy()[0]

  assert ball.sum() > 200 and room.sum() > 5000 and np.abs(expected[ball]).max() > 20
  for part in (ball, room):
    error = np.abs(velocity - expected)[part]
    assert error.max() < 0.02 * np.abs(expected[part]).max()


def test_moving_blurs_the_image(folder) -> None:
  env = _make_env(folder, 2)
  env.reset()
  camera = env.scene["camera"]
  camera.place(*(torch.tensor(v, device=DEVICE) for v in ([0, 1], [0, 0], [0.0, 0.0])))
  camera.model.exposure_time[1] = 0.033
  turning = torch.tensor([[0, 0, 0, 0, 0, 1.0]], device=DEVICE).repeat(2, 1)
  env.scene["robot"].write_root_link_velocity_to_sim(turning)
  env.sim.forward()
  _step(env)  # the camera films every second step
  sharp, smeared = _step(env).float()
  edges = [(image[:, 1:] - image[:, :-1]).abs().mean() for image in (sharp, smeared)]

  assert edges[1] < 0.8 * edges[0]
  assert smeared.mean().item() == pytest.approx(sharp.mean().item(), rel=0.03)
