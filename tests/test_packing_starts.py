"""Kangaroo goes on from a stored state as if nothing had happened."""

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from pal_mjlab.tasks.manipulation.mdp.actions import (
  GripperActionCfg,
  action_target,
  hold_still,
)
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from test_upper_body_action import standing_env_cfg

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

FINGERS = ("gripper_left_finger_joint", "gripper_right_finger_joint")


@pytest.fixture(scope="module")
def standing():
  """Two robots without anything around them."""
  cfg = standing_env_cfg()
  cfg.actions = {
    "upper_body": cfg.actions["upper_body"],
    "grippers": GripperActionCfg(),
  }
  env = ManagerBasedRlEnv(cfg, get_test_device())
  yield env
  env.close()


def test_a_command_names_the_opening_and_the_gripper_goes_there(standing) -> None:
  standing.reset()
  term = standing.action_manager.get_term("grippers")
  action = torch.zeros((2, 18))
  assert term.action_dim == 2
  assert action_target(standing, "grippers").cpu() == pytest.approx(0.07)

  def move(left: float, right: float, steps: int) -> list[float]:
    action[:, 16:] = torch.tensor([left, right])
    for _ in range(steps):
      standing.step(action)
    return action_target(standing, "grippers")[0].tolist()

  # At 0.14 m/s. Zero wants it half open, and it stops there.
  assert move(-1.0, 0.0, 10) == pytest.approx([0.042, 0.042], abs=1e-5)
  assert move(-1.0, 0.0, 10) == pytest.approx([0.014, 0.035], abs=1e-5)
  assert move(-1.0, -1.0, 50) == pytest.approx([0.0, 0.0], abs=1e-7)
  fingers = standing.scene["robot"].find_joints(FINGERS, preserve_order=True)[0]
  opening = standing.scene["robot"].data.joint_pos[:, fingers]
  assert opening.abs().max() < 0.003
  assert move(5.0, 0.5, 10) == pytest.approx([0.028, 0.028], abs=1e-5)
  assert move(1.0, 0.5, 50) == pytest.approx([0.07, 0.0525], abs=1e-5)


def test_holding_still_leaves_every_target_where_it_is(standing) -> None:
  standing.reset()
  dice = torch.Generator().manual_seed(0)
  for _ in range(15):
    standing.step(torch.randn((2, 18), generator=dice))
  names = ("upper_body", "grippers")
  before = [action_target(standing, name).clone() for name in names]
  assert before[1].min() > 0.001 and before[1].max() < 0.069

  still = hold_still(standing)
  for _ in range(20):
    standing.step(still)

  for name, target in zip(names, before, strict=True):
    assert torch.allclose(action_target(standing, name), target, atol=1e-6), name


def _go_on_in_the_second(env, with_commands: bool) -> float:
  """Joints' greatest difference, rad, when the second robot goes on like the first."""
  env.reset()
  dice = torch.Generator().manual_seed(3)
  robot, [gripper] = env.scene["robot"], env.scene["robot"].actuators[-1:]
  terms = [env.action_manager.get_term(name) for name in ("upper_body", "grippers")]
  first, second = torch.tensor([[0], [1]], device=env.device)

  def move_alike(steps: int) -> None:
    for _ in range(steps):
      env.step(torch.randn((1, 18), generator=dice).repeat(2, 1).clamp(-1, 1))

  move_alike(40)
  commands = [term.state(first) for term in (*terms, gripper)]
  pose, velocity = robot.data.root_link_pose_w[first], robot.data.root_link_vel_w[first]
  joints = robot.data.joint_pos[first].clone(), robot.data.joint_vel[first].clone()
  pose[:, :3] += env.scene.env_origins[second] - env.scene.env_origins[first]
  env.reset(env_ids=second)
  robot.write_root_link_pose_to_sim(pose, second)
  robot.write_root_link_velocity_to_sim(velocity, second)
  robot.write_joint_state_to_sim(*joints, env_ids=second)
  if with_commands:
    for term, state in zip((*terms, gripper), commands, strict=True):
      term.restore(second, state)
  env.action_manager.reset(second)
  env.sim.forward()
  move_alike(50)
  now = robot.data.joint_pos
  return (now[0] - now[1]).abs().max().item()


def test_the_commands_go_on_in_another_robot(standing) -> None:
  assert _go_on_in_the_second(standing, with_commands=True) < 0.02
  assert _go_on_in_the_second(standing, with_commands=False) > 0.05


def test_a_restored_command_is_used_once(standing) -> None:
  standing.reset()
  term = standing.action_manager.get_term("grippers")
  ids = torch.tensor([1], device=standing.device)
  term.restore(ids, {"target": torch.full((1, 2), 0.01, device=standing.device)})
  standing.action_manager.reset(ids)
  assert term.target.tolist() == [pytest.approx([0.07] * 2), pytest.approx([0.01] * 2)]
  standing.action_manager.reset(ids)
  assert term.target.cpu() == pytest.approx(0.07)
