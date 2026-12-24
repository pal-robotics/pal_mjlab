"""Tests for the 7-DoF Kangaroo whose grippers open and close."""

import re
from dataclasses import replace

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device
from mjlab.entity import Entity, EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation
from pal_mjlab.robots import (
  get_kangaroo_grippers_robot_cfg,
  get_kangaroo_moving_grippers_robot_cfg,
)
from pal_mjlab.robots.pal_kangaroo.kangaroo_constants import (
  get_kangaroo_moving_grippers_spec,
)
from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import (
  GRIPPER_STROKE,
  KANGAROO_FULL_XML,
  grasping_solver_cfg,
  gripper_joint_pos,
)

HALF_CUBE = 0.02


def _held_robot_spec() -> mujoco.MjSpec:
  """The robot hung by its base."""
  spec = get_kangaroo_moving_grippers_spec()
  spec.delete(spec.joint("origin"))
  return spec


def _cube_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  cube = spec.worldbody.add_body(name="cube")
  cube.add_freejoint(name="cube")
  cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[HALF_CUBE] * 3, mass=0.3)
  return spec


@pytest.fixture(scope="module")
def world() -> tuple[Scene, Simulation]:
  robot = replace(get_kangaroo_moving_grippers_robot_cfg(), spec_fn=_held_robot_spec)
  entities = {"robot": robot, "cube": EntityCfg(spec_fn=_cube_spec)}
  device = get_test_device()
  scene = Scene(SceneCfg(num_envs=2, entities=entities), device)
  sim_cfg = SimulationCfg(nconmax=100, njmax=600, mujoco=grasping_solver_cfg())
  sim = Simulation(2, sim_cfg, scene.compile(), device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  return scene, sim


def test_robot_of_the_policies_keeps_its_welded_grippers() -> None:
  joints = Entity(get_kangaroo_grippers_robot_cfg()).joint_names
  assert not [name for name in joints if "gripper" in name]


@pytest.mark.parametrize("side", ["left", "right"])
def test_hand_weighs_as_in_the_full_model(world, side) -> None:
  full = mujoco.MjModel.from_xml_path(str(KANGAROO_FULL_XML))
  hand = f"arm_{side}_7_link"
  body = world[1].mj_model.body(f"robot/{hand}")
  assert body.subtreemass == pytest.approx(full.body(hand).subtreemass)
  assert body.mass == pytest.approx(full.body(hand).mass)


def test_only_feet_and_grippers_have_friction(world) -> None:
  model = world[1].mj_model
  for geom in map(model.geom, range(model.ngeom)):
    if not geom.name.endswith("_collision"):
      continue
    expected = (1, None)
    if "gripper_" in geom.name:
      expected = (4, 0.9)
    elif "_foot" in geom.name:
      expected = (3, 0.6)
    assert geom.condim == expected[0], geom.name
    assert expected[1] is None or geom.friction[0] == expected[1], geom.name


@pytest.mark.parametrize("side", ["left", "right"])
def test_fingertips_are_as_far_apart_as_the_joint_says(world, side) -> None:
  """As on the robot, whose transmission reports the gap between them."""
  model = world[1].mj_model
  data = mujoco.MjData(model)
  tips = [
    model.geom(f"robot/gripper_{side}_fingertip_{finger}_collision").id
    for finger in ("left", "right")
  ]
  for opening in np.linspace(0.005, GRIPPER_STROKE, 14):
    for name, value in gripper_joint_pos(opening).items():
      for joint in map(model.joint, range(model.njnt)):
        if re.fullmatch(name, joint.name.split("/")[-1]):
          data.qpos[joint.qposadr] = value
    mujoco.mj_kinematics(model, data)
    gap = mujoco.mj_geomDistance(model, data, *tips, 0.1, None)
    assert gap == pytest.approx(opening, abs=5e-5)


def test_fingers_start_where_the_screws_put_them(world) -> None:
  scene, sim = world
  model = sim.mj_model
  start = dict(
    zip(
      scene["robot"].joint_names,
      scene["robot"].data.default_joint_pos[0].tolist(),
      strict=True,
    )
  )
  couplings = 0
  for i in range(model.neq):
    if model.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT:
      continue
    screw, finger = (
      start[model.joint(j[i]).name.split("/")[-1]]
      for j in (model.eq_obj1id, model.eq_obj2id)
    )
    assert screw == pytest.approx(np.polyval(model.eq_data[i, 4::-1], finger), abs=1e-5)
    assert screw == pytest.approx(GRIPPER_STROKE)
    couplings += 1
  assert couplings == 14


def test_closes_on_a_cube_holds_it_and_lets_it_go(world) -> None:
  scene, sim = world
  robot, cube = scene["robot"], scene["cube"]
  scene.reset()
  target = robot.data.default_joint_pos.clone()
  screw = robot.find_joints("gripper_left_finger_joint")[0]
  tips = robot.find_bodies("gripper_left_fingertip_.*_link")[0]
  hand = robot.find_bodies("arm_left_7_link")[0]

  def step(count: int) -> None:
    for _ in range(count):
      robot.set_joint_position_target(target)
      scene.write_data_to_sim()
      sim.step()
      scene.update(sim.mj_model.opt.timestep)

  def in_hand() -> torch.Tensor:
    return cube.data.root_link_pos_w - robot.data.body_link_pos_w[:, hand].squeeze(1)

  robot.write_joint_state_to_sim(target, torch.zeros_like(target))
  sim.forward()
  scene.update(0.0)
  pose = cube.data.default_root_state[:, :7].clone()
  quat = robot.data.body_link_quat_w[:, hand].squeeze(1)
  target[:, screw] = 0.0
  for _ in range(200):  # The cube stays in place until the fingers have it.
    pads = robot.data.body_link_pos_w[:, tips].mean(1)
    pose[:, :3] = pads + 0.027 * torch.nn.functional.normalize(
      pads - robot.data.body_link_pos_w[:, hand].squeeze(1), dim=-1
    )
    pose[:, 3:] = quat
    cube.write_root_link_pose_to_sim(pose)
    cube.write_root_link_velocity_to_sim(torch.zeros(2, 6, device=pose.device))
    step(1)
  step(100)
  held = in_hand()
  opening = robot.data.joint_pos[:, screw]
  # The contacts give by a millimetre on each side.
  assert opening.cpu() == pytest.approx(2 * HALF_CUBE, abs=2.5e-3)
  step(1000)
  assert ((in_hand() - held).norm(dim=-1) < 5e-4).all()

  target[:, screw] = GRIPPER_STROKE
  step(200)
  assert ((in_hand() - held).norm(dim=-1) > 0.2).all()
