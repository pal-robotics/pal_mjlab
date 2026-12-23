"""Kangaroo stands on a whole-body controller while its upper body is commanded."""

from dataclasses import replace

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_pos_rel, time_out
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_euler_xyz
from pal_mjlab.robots import get_kangaroo_moving_grippers_robot_cfg
from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import grasping_solver_cfg
from pal_mjlab.tasks.manipulation.mdp.actions import UpperBodyActionCfg
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

ELBOW, HEIGHT = "arm_left_4_joint", -1


def standing_env_cfg(controller: str = "wbc_v2009") -> ManagerBasedRlEnvCfg:
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=2,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_kangaroo_moving_grippers_robot_cfg()},
    ),
    observations={
      "all": ObservationGroupCfg(terms={"q": ObservationTermCfg(func=joint_pos_rel)})
    },
    actions={
      "fingers": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=("gripper_.*_finger_joint",),
        use_default_offset=True,
      ),
      "upper_body": UpperBodyActionCfg(controller=controller),
    },
    events={"pose": EventTermCfg(func=reset_scene_to_default, mode="reset")},
    terminations={"time_out": TerminationTermCfg(func=time_out, time_out=True)},
    sim=SimulationCfg(nconmax=120, njmax=600, mujoco=grasping_solver_cfg()),
    decimation=4,
    episode_length_s=60.0,
  )


@pytest.fixture(scope="module")
def env():
  env = ManagerBasedRlEnv(standing_env_cfg(), get_test_device())
  yield env
  env.close()


def _step(env, steps: int, **speeds: float) -> None:
  """Move these targets at these speeds, from -1 to 1, and hold the others."""
  term = env.action_manager.get_term("upper_body")
  action = torch.zeros((env.num_envs, env.action_manager.total_action_dim))
  for name, speed in speeds.items():
    column = HEIGHT if name == "height" else term.joint_names.index(name)
    action[:, 2:][:, column] = speed
  for _ in range(steps):
    env.step(action)


def test_without_action_it_stands_still(env) -> None:
  env.reset()
  robot = env.scene["robot"]
  start, place = robot.data.joint_pos.clone(), robot.data.root_link_pos_w.clone()

  _step(env, 250)

  term = env.action_manager.get_term("upper_body")
  assert term.action_dim == 16
  joints = robot.find_joints(term.joint_names, preserve_order=True)[0]
  assert (robot.data.joint_pos - start)[:, joints].abs().max() < 0.08
  assert (robot.data.root_link_pos_w - place)[:, :2].norm(dim=1).max() < 0.05
  assert robot.data.root_link_pos_w[:, 2].cpu() == pytest.approx(0.906, abs=0.02)


def test_an_action_moves_the_targets_and_the_robot_follows(env) -> None:
  env.reset()
  robot, term = env.scene["robot"], env.action_manager.get_term("upper_body")
  _step(env, 50)
  before = term.target.clone()

  _step(env, 50, **{ELBOW: 0.5, "pelvis_2_joint": 0.25})
  _step(env, 100, height=-1.0)

  moved = (term.target - before)[0].cpu()
  elbow, waist = (term.joint_names.index(n) for n in (ELBOW, "pelvis_2_joint"))
  assert moved[elbow] == pytest.approx(1.0, abs=1e-4)
  assert moved[waist] == pytest.approx(0.5, abs=1e-4)
  assert moved[HEIGHT] == pytest.approx(-0.3 + 0.004, abs=0.005)
  assert moved.count_nonzero() == 3
  _step(env, 50)
  joints = robot.find_joints(term.joint_names, preserve_order=True)[0]
  assert (robot.data.joint_pos[:, joints] - term.target[:, :-1]).abs().max() < 0.08
  assert (robot.data.root_link_pos_w[:, 2] - term.target[:, -1]).abs().max() < 0.03


def test_the_targets_stay_within_the_limits(env) -> None:
  env.reset()
  term = env.action_manager.get_term("upper_body")
  limits = env.scene["robot"].data.soft_joint_pos_limits[0]
  elbow = env.scene["robot"].find_joints(ELBOW)[0][0]

  _step(env, 150, **{ELBOW: 5.0, "height": 1.0})

  target = term.target[0]
  assert target[term.joint_names.index(ELBOW)] == limits[elbow, 1]
  assert target[HEIGHT].item() == pytest.approx(0.95)


def test_a_reset_starts_from_where_the_robot_is(env) -> None:
  env.reset()
  term = env.action_manager.get_term("upper_body")
  start = term.target.clone()
  _step(env, 20, **{ELBOW: 1.0})
  robot = env.scene["robot"]
  turned = quat_from_euler_xyz(*torch.tensor([[0.0], [0.0], [1.0]], device=env.device))
  place = robot.data.root_link_pos_w[1:]
  ids = torch.tensor([1], device=env.device)
  robot.write_root_link_pose_to_sim(torch.cat([place, turned], 1), ids)
  env.sim.forward()

  env.reset(env_ids=ids)
  _step(env, 1)

  elbow = term.joint_names.index(ELBOW)
  assert term.target[0, elbow] > start[0, elbow] + 0.7
  assert term.target[1].cpu() == pytest.approx(start[1].cpu(), abs=1e-5)
  _step(env, 100)
  assert robot.data.heading_w[1].item() == pytest.approx(0.0, abs=0.05)


def test_the_controller_is_told_what_the_robot_would_tell_it(env) -> None:
  """The layout of pal_policy_controller, which supermimic's export_pal.py writes down."""
  env.reset()
  robot, term = env.scene["robot"], env.action_manager.get_term("upper_body")
  _step(env, 1)
  angles = torch.tensor([[0.2, -0.3, 0.4], [-0.1, 0.25, -2.0]], device=env.device)
  tilt = quat_from_euler_xyz(*angles.T)
  place = robot.data.root_link_pos_w
  robot.write_root_link_pose_to_sim(torch.cat([place, tilt], 1))
  spin = torch.tensor([[0.0, 0, 0, 0.1, 0.2, 0.3]], device=env.device).repeat(2, 1)
  robot.write_root_link_velocity_to_sim(spin)
  env.sim.forward()
  velocity = torch.arange(16.0, device=env.device).repeat(2, 1) / 10

  told = term.observe(velocity)

  down, spinning, _, _, _, goal, base_velocity, height = told.split(
    [3, 3, 28, 28, 28, 6 * 38, 3, 1], 1
  )
  to_base = matrix_from_quat(tilt).transpose(1, 2)
  assert torch.allclose(down, -to_base[:, :, 2], atol=1e-5)
  assert torch.allclose(spinning, robot.data.root_link_ang_vel_b)
  for number, frame in enumerate(goal.split(38, 1)):
    roll, joints, roll_speed, speeds, rotation = frame.split([1, 15, 1, 15, 6], 1)
    ahead = term.target + number * 0.02 * velocity
    assert torch.allclose(joints, ahead[:, :-1], atol=1e-5)
    assert torch.allclose(speeds, velocity[:, :-1])
    assert not roll.any() and not roll_speed.any()
    # It is to face where it faced at the reset, upright: the first two columns.
    assert torch.allclose(rotation[:, :3], to_base[:, :, 0], atol=1e-5)
    assert torch.allclose(rotation[:, 3:], to_base[:, :, 1], atol=1e-5)
  assert not base_velocity.any()
  assert torch.allclose(height, term.target[:, -1:])


def test_an_untrained_policy_does_not_make_it_fall(env) -> None:
  env.reset()
  dice = torch.Generator().manual_seed(0)

  for _ in range(400):
    env.step(torch.randn((2, env.action_manager.total_action_dim), generator=dice))

  assert env.scene["robot"].data.projected_gravity_b[:, 2].max() < -0.95


def test_another_controller_is_one_setting() -> None:
  env = ManagerBasedRlEnv(standing_env_cfg("wbc_v2011"), get_test_device())
  env.reset()
  _step(env, 250)

  assert env.scene["robot"].data.projected_gravity_b[:, 2].max() < -0.99
  env.close()


def test_a_motion_head_is_refused() -> None:
  with pytest.raises(ValueError, match="wbc_v2008 is not an upper-body head"):
    ManagerBasedRlEnv(standing_env_cfg("wbc_v2008"), get_test_device())


def test_a_robot_with_other_gains_is_refused() -> None:
  cfg = standing_env_cfg()
  robot = cfg.scene.entities["robot"]
  first, *others = robot.articulation.actuators
  softer = replace(first, stiffness=0.5 * first.stiffness)
  articulation = replace(robot.articulation, actuators=(softer, *others))
  cfg.scene.entities["robot"] = replace(robot, articulation=articulation)

  with pytest.raises(ValueError, match="leg_left_1_joint"):
    ManagerBasedRlEnv(cfg, get_test_device())


def test_another_control_step_is_refused() -> None:
  cfg = standing_env_cfg()
  cfg.decimation = 2

  with pytest.raises(ValueError, match="0.02 s"):
    ManagerBasedRlEnv(cfg, get_test_device())
