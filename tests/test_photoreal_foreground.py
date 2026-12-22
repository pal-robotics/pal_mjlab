"""Tests for the physically based foreground: the robot, the table and the objects."""

import mujoco
import numpy as np
import pytest

mjwarp = pytest.importorskip("mujoco_warp", minversion="4.2")

import torch  # noqa: E402
import warp as wp  # noqa: E402
from mjlab.scene import Scene  # noqa: E402
from mjlab.sim import SimulationCfg  # noqa: E402
from mjlab.sim.sim import Simulation  # noqa: E402
from pal_mjlab.photoreal.camera_mount import TORSO_D435I, CameraMount  # noqa: E402
from pal_mjlab.photoreal.demo_scene import (  # noqa: E402
  manipulation_scene_cfg,
  write_default_state,
)
from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import (  # noqa: E402
  KANGAROO_FULL_XML,
)

DEVICE = "cuda:0"
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

WHITE = np.ones((32, 64, 3), np.float32)


def _foreground(*args, **kwargs):
  pytest.importorskip("raywarp")
  from pal_mjlab.photoreal.foreground import RaywarpForeground

  return RaywarpForeground(*args, **kwargs)


def _images(foreground) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  return (
    foreground.linear.numpy().copy(),
    foreground.coverage.numpy().copy(),
    foreground.distance.numpy().copy(),
  )


def _all(num_envs: int) -> wp.array:
  return wp.ones(num_envs, dtype=wp.int32, device=DEVICE)


def _turn(foreground, index: list[int], yaw: list[float]) -> None:
  foreground.set_environment(
    torch.arange(len(index), device=DEVICE),
    torch.tensor(index, device=DEVICE),
    torch.tensor(yaw, device=DEVICE),
  )


def _from_above(add_geom, environments: list[np.ndarray], num_envs: int = 1, **kwargs):
  """Something matt and white seen from 3 m above: +x is right, +y is up."""
  spec = mujoco.MjSpec()
  spec.add_material(name="matt", rgba=[1, 1, 1, 1], roughness=1, metallic=0, specular=0)
  add_geom(spec.worldbody.add_body(name="thing"))
  mount = CameraMount("top", "world", (0, 0, 3), (1, 0, 0, 0), 30.0, 64, 64)
  mount.add_to(spec)
  mj_model = spec.compile()
  mj_data = mujoco.MjData(mj_model)
  mujoco.mj_forward(mj_model, mj_data)
  with wp.ScopedDevice(DEVICE):
    model = mjwarp.put_model(mj_model)
    data = mjwarp.put_data(mj_model, mj_data, nworld=num_envs)
    return _foreground(mj_model, model, data, mount, environments, **kwargs)


def _ball(environments: list[np.ndarray], num_envs: int = 1, **kwargs):
  def add_geom(body) -> None:
    sphere = mujoco.mjtGeom.mjGEOM_SPHERE
    body.add_geom(type=sphere, size=[0.5, 0, 0], material="matt")

  return _from_above(add_geom, environments, num_envs, **kwargs)


@pytest.fixture(scope="module")
def robot_scene() -> tuple[Scene, Simulation]:
  scene = Scene(manipulation_scene_cfg(2), DEVICE)
  TORSO_D435I.add_to(scene.spec)
  sim = Simulation(2, SimulationCfg(nconmax=200, njmax=800), scene.compile(), DEVICE)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  return scene, sim


def _robot_foreground(sim: Simulation):
  return _foreground(sim.mj_model, sim.wp_model, sim.wp_data, TORSO_D435I, [WHITE])


def _move_base(scene: Scene, sim: Simulation, env_ids: list[int], dx: float) -> None:
  pose = scene["robot"].data.root_link_pose_w[env_ids].clone()
  pose[:, 0] += dx
  scene["robot"].write_root_link_pose_to_sim(
    pose, env_ids=torch.tensor(env_ids, device=DEVICE)
  )
  sim.forward()


def test_mount_is_where_the_full_model_has_the_camera() -> None:
  model = mujoco.MjModel.from_xml_path(str(KANGAROO_FULL_XML))
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  parent = data.body("pelvis_2_link")
  optical = data.body("torso_front_up_rgbd_camera_color_optical_frame")
  to_parent = parent.xmat.reshape(3, 3).T
  # An optical frame looks along +z with y down, a MuJoCo camera along -z with y up.
  expected = to_parent @ optical.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
  mounted = np.zeros(9)
  quat = np.array(TORSO_D435I.quat)
  mujoco.mju_quat2Mat(mounted, quat / np.linalg.norm(quat))
  chord = np.linalg.norm(expected - mounted.reshape(3, 3)) / np.sqrt(8)

  assert np.allclose(
    TORSO_D435I.pos, to_parent @ (optical.xpos - parent.xpos), atol=1e-4
  )
  assert np.degrees(2 * np.arcsin(chord)) < 0.01


@needs_gpu
def test_draws_the_robot(robot_scene) -> None:
  scene, sim = robot_scene
  write_default_state(scene, sim)
  foreground = _robot_foreground(sim)
  foreground.draw(_all(2))
  linear, coverage, distance = _images(foreground)

  assert linear.shape == (2, 120, 212, 3)
  assert 0.05 < (coverage > 0.5).mean() < 0.95
  assert np.isfinite(distance[coverage > 0.99]).mean() > 0.999
  assert np.isinf(distance[coverage == 0]).mean() > 0.999


@needs_gpu
def test_white_ball_in_a_white_room_disappears() -> None:
  ball = _ball([WHITE])
  ball.draw(_all(1))
  linear, coverage, _ = _images(ball)
  edge = (coverage > 0.05) & (coverage < 0.95)

  assert np.allclose(linear[coverage > 0.99], 1.0, atol=0.1)
  assert edge.any()
  assert np.allclose(linear[edge].mean(-1), coverage[edge], atol=0.1)


@needs_gpu
@pytest.mark.parametrize("samples, soft_edges", [(1, False), (2, True)])
def test_samples_soften_the_edges(samples: int, soft_edges: bool) -> None:
  ball = _ball([WHITE], samples=samples)
  ball.draw(_all(1))
  coverage = ball.coverage.numpy()

  assert ((coverage > 0.01) & (coverage < 0.99)).any() == soft_edges


@needs_gpu
def test_things_are_turned_as_mujoco_turns_them() -> None:
  def add_geom(body) -> None:
    body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[0.5, 0.05, 0.05],
      quat=[np.cos(np.pi / 12), 0, 0, np.sin(np.pi / 12)],
      material="matt",
    )

  bar = _from_above(add_geom, [WHITE])
  bar.draw(_all(1))
  row, column = np.nonzero(bar.coverage.numpy()[0] > 0.5)
  slope = np.polyfit(column, -row, 1)[0]

  assert np.degrees(np.arctan(slope)) == pytest.approx(30, abs=2)


@needs_gpu
def test_each_environment_has_its_own_light() -> None:
  ball = _ball([WHITE * [1, 0.05, 0.05], WHITE * [0.05, 0.05, 1]], num_envs=2)
  _turn(ball, [0, 1], [0.0, 0.0])
  ball.draw(_all(2))
  colour = ball.linear.numpy().mean((1, 2))

  assert colour[0, 0] > 3 * colour[0, 2]
  assert colour[1, 2] > 3 * colour[1, 0]


@needs_gpu
def test_light_turns_with_yaw() -> None:
  # The centre column of a map looks along +x.
  bright_x = np.full((32, 64, 3), 0.05, np.float32)
  bright_x[12:20, 28:36] = 5.0
  ball = _ball([bright_x], num_envs=2)
  _turn(ball, [0, 0], [0.0, np.pi / 2])
  ball.draw(_all(2))
  light = ball.linear.numpy().sum(-1)
  right, left = light[:, :, 36:].sum((1, 2)), light[:, :, :28].sum((1, 2))
  up, down = light[:, :28].sum((1, 2)), light[:, 36:].sum((1, 2))

  assert right[0] > 1.5 * left[0] and 0.9 < up[0] / down[0] < 1.1
  assert up[1] > 1.5 * down[1] and 0.9 < right[1] / left[1] < 1.1


@needs_gpu
def test_moving_the_robot_changes_the_replayed_image(robot_scene) -> None:
  scene, sim = robot_scene
  write_default_state(scene, sim)
  foreground = _robot_foreground(sim)
  for _ in range(3):  # enough for the renderer to record its graph and replay it
    foreground.draw(_all(2))
  before = foreground.linear.numpy().copy()
  _move_base(scene, sim, [0, 1], 0.1)
  foreground.draw(_all(2))
  replayed = foreground.linear.numpy().copy()
  fresh = _robot_foreground(sim)
  fresh.draw(_all(2))

  assert np.abs(replayed - before).max() > 0.05
  assert np.abs(replayed - fresh.linear.numpy()).max() < 1e-3


@needs_gpu
def test_inactive_environments_keep_their_image(robot_scene) -> None:
  scene, sim = robot_scene
  write_default_state(scene, sim)
  foreground = _robot_foreground(sim)
  foreground.draw(_all(2))
  before = _images(foreground)
  _move_base(scene, sim, [0, 1], 0.1)
  foreground.draw(wp.array([1, 0], dtype=wp.int32, device=DEVICE))

  for old, new in zip(before, _images(foreground), strict=True):
    assert (new[1] == old[1]).all()
    assert (new[0] != old[0]).any()


@needs_gpu
def test_furniture_can_move_differently_in_every_environment() -> None:
  # mjlab puts entities without joints, such as a table, on mocap bodies.
  spec = mujoco.MjSpec()
  table = spec.worldbody.add_body(name="table", mocap=True)
  table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.2])
  mount = CameraMount("top", "world", (0, 0, 3), (1, 0, 0, 0), 30.0, 64, 64)
  mount.add_to(spec)
  mj_model = spec.compile()
  mj_data = mujoco.MjData(mj_model)
  mujoco.mj_forward(mj_model, mj_data)
  with wp.ScopedDevice(DEVICE):
    model = mjwarp.put_model(mj_model)
    data = mjwarp.put_data(mj_model, mj_data, nworld=2)
    foreground = _foreground(mj_model, model, data, mount, [WHITE])
    foreground.draw(_all(2))
    before = foreground.coverage.numpy().copy()
    data.mocap_pos.assign(np.float32([[[0, 0, 0]], [[0.4, 0, 0]]]))
    mjwarp.kinematics(model, data)
    foreground.draw(_all(2))
  after = foreground.coverage.numpy()

  assert np.array_equal(after[0], before[0])
  assert after[1, :, 40:].sum() > before[1, :, 40:].sum() + 50


@needs_gpu
def test_simulated_ground_is_left_to_the_room() -> None:
  spec = mujoco.MjSpec()
  ground = spec.worldbody.add_body(name="terrain")  # mjlab's name for it
  ground.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01])
  ball = spec.worldbody.add_body(name="ball", pos=[0, 0, 0.5])
  ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.2, 0, 0])
  mount = CameraMount("top", "world", (0, 0, 3), (1, 0, 0, 0), 30.0, 64, 64)
  mount.add_to(spec)
  mj_model = spec.compile()
  mj_data = mujoco.MjData(mj_model)
  mujoco.mj_forward(mj_model, mj_data)
  with wp.ScopedDevice(DEVICE):
    model = mjwarp.put_model(mj_model)
    data = mjwarp.put_data(mj_model, mj_data, nworld=1)
    foreground = _foreground(mj_model, model, data, mount, [WHITE])
    foreground.draw(_all(1))
  coverage = foreground.coverage.numpy()[0]

  assert coverage[32, 32] == 1 and coverage[2, 2] == 0
  assert mj_model.geom_group.tolist() == [0, 0]  # the model itself is not touched
