"""Kangaroo goes on from a stored state as if nothing had happened."""

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from packing_env import packing_env_cfg
from pal_mjlab.tasks.manipulation.mdp.actions import (
  GripperActionCfg,
  action_target,
  hold_still,
)
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing.progress import grip, touched
from pal_mjlab.tasks.manipulation.packing.starts import (
  KINDS,
  StartStates,
  start_at,
)
from pal_mjlab.tasks.manipulation.scenarios.scenario import SCENE_FIELDS
from pal_mjlab.tasks.manipulation.scenarios.table import Table, TableRanges
from test_eurobox import unpainted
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


@pytest.fixture(scope="module")
def packing():
  cfg = packing_env_cfg(4, TableRanges(box_short=(0.04, 0.055)))
  cfg.actions["grippers"] = GripperActionCfg()
  with unpainted():
    env = ManagerBasedRlEnv(cfg, get_test_device())
  yield env
  env.close()


GIVERS, TAKERS = [0, 1], [3, 2]


@pytest.fixture(scope="module")
def held(packing) -> tuple[StartStates, torch.Tensor, torch.Tensor]:
  """Two robots with a box in the left hand, all moving, and where box and joints of the
  same robots were a second later."""
  packing.reset(seed=0)
  robot, box = packing.scene["robot"], packing.scene["box"]
  hand = robot.find_bodies("gripper_left_grasping_link")[0]
  action = torch.zeros((4, 18))
  action[:, -2] = -1.0
  # Its long side goes across the hand, whose x points out of it and y to a finger.
  ahead, across = torch.tensor(
    [[[0.005, 0, 0]], [[0, -(0.5**0.5), 0]]], device=packing.device
  )
  turn = torch.cat([across.new_full((1, 1), 0.5**0.5), across], 1).repeat(4, 1)
  for _ in range(40):  # The box stays in place until the fingers have it.
    place, quat = robot.data.body_link_pose_w[:, hand].squeeze(1).split([3, 4], 1)
    place = place + quat_apply(quat, ahead.repeat(4, 1))
    box.write_root_link_pose_to_sim(torch.cat([place, quat_mul(quat, turn)], 1))
    box.write_root_link_velocity_to_sim(torch.zeros((4, 6), device=packing.device))
    packing.step(action)
  _move(packing, 20, seed=1)
  states = StartStates.capture(packing, _ids(packing, GIVERS))
  _move(packing, 50, seed=2)
  away = box.data.root_link_pos_w - robot.data.body_link_pos_w[:, hand].squeeze(1)
  assert (away.norm(dim=1) < 0.03).all()
  return states, *_places(packing, GIVERS)


def _ids(env, numbers: list[int]) -> torch.Tensor:
  return torch.tensor(numbers, device=env.device)


def _move(env, steps: int, seed: int) -> None:
  """Everyone moves alike, with the left hand closed."""
  dice = torch.Generator().manual_seed(seed)
  for _ in range(steps):
    action = torch.randn((1, 18), generator=dice).repeat(env.num_envs, 1).clamp(-1, 1)
    action[:, -2] = -1.0
    env.step(action)


def _places(env, robots: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
  """The box from the robot's origin, and the joints."""
  box = env.scene["box"].data.root_link_pos_w - env.scene.env_origins
  return box[robots].clone(), env.scene["robot"].data.joint_pos[robots].clone()


def _taken_over(env, held, with_commands: bool) -> tuple[float, float]:
  """How far others that go on from these states end from the first: the box in metres,
  and the joints in radians."""
  states, box, joints = held
  env.reset()
  takers = _ids(env, TAKERS)
  start_at(env, takers, states, torch.arange(2, device=env.device))
  if not with_commands:
    env.scene.reset(takers)
    env.action_manager.reset(takers)
  _move(env, 50, seed=2)
  other_box, other_joints = _places(env, TAKERS)
  return (
    (box - other_box).norm(dim=1).max().item(),
    (joints - other_joints).abs().max().item(),
  )


def test_a_state_goes_on_as_if_nothing_happened(packing, held) -> None:
  box, joints = _taken_over(packing, held, with_commands=True)
  assert box < 0.002
  assert joints < 0.02


def test_without_targets_the_box_slips(packing, held) -> None:
  box, joints = _taken_over(packing, held, with_commands=False)
  assert box > 0.02
  assert joints > 0.05


def _everything(env, robots: list[int]) -> dict[str, torch.Tensor]:
  """All that a reset may change of these robots."""
  data, model, everyone = env.sim.data, env.sim.model, _ids(env, robots)
  fields = (*SCENE_FIELDS, "body_mass", "body_inertia", "body_subtreemass")
  return {
    **{name: getattr(model, name)[robots].clone() for name in fields},
    **{name: getattr(data, name)[robots].clone() for name in ("qpos", "qvel")},
    **{k: v.clone() for k, v in StartStates.capture(env, everyone).values.items()},
  }


def test_the_grip_falls_step_by_step_as_the_hand_opens(packing, held) -> None:
  packing.reset()
  start_at(
    packing, _ids(packing, TAKERS), held[0], torch.arange(2, device=packing.device)
  )
  action = hold_still(packing)
  for _ in range(5):
    packing.step(action)
  forces = [grip(packing)[TAKERS]]
  assert (forces[0] > 90).all() and (forces[0] < 190).all()

  action[:, -2] = 1.0
  for _ in range(4):
    for _ in range(4):
      packing.step(action)
    forces.append(grip(packing)[TAKERS])

  assert touched(packing)[TAKERS].all()
  assert (torch.stack(forces).diff(dim=0) < 0).all()
  assert (forces[0] - forces[-1] > 60).all()
  for _ in range(20):
    packing.step(action)
  # A box may still lean on the open hand, but nothing squeezes it.
  assert (grip(packing) < 30).all()


def test_restoring_some_leaves_the_others_alone(packing, held) -> None:
  packing.reset()
  _move(packing, 10, seed=3)
  before = _everything(packing, [0, 2])
  start_at(packing, _ids(packing, [1, 3]), held[0], _ids(packing, [0, 0]))
  after = _everything(packing, [0, 2])
  for name, value in before.items():
    assert torch.equal(value, after[name]), name


def test_the_whole_scene_comes_along(packing, held) -> None:
  """Table, crate and box too: their sizes, masses, frictions and places."""
  packing.reset()
  taker = _ids(packing, [2])
  start_at(packing, taker, held[0], _ids(packing, [1]))
  again = StartStates.capture(packing, taker)
  assert len(again) == 1
  for name, value in held[0].values.items():
    assert torch.allclose(again.values[name][0], value[1], atol=1e-5), name


def test_states_are_the_same_from_a_file(held, tmp_path) -> None:
  held[0].save(tmp_path / "new" / "states.pt")
  again = StartStates.load(tmp_path / "new" / "states.pt", get_test_device(), Table())
  assert again.values.keys() == held[0].values.keys()
  assert all(torch.equal(again.values[k], v) for k, v in held[0].values.items())


def test_a_file_knows_its_kinds_by_name(held, tmp_path) -> None:
  """So that a library still means the same when a kind is added."""
  file = tmp_path / "states.pt"
  states = held[0].take(torch.tensor([0, 1]))
  states.values["kind"][:] = torch.tensor([KINDS.index("in_hand"), 0])
  states.save(file)
  content = torch.load(file, weights_only=True)
  content["kinds"] = ("in_hand", "real")
  content["values"]["kind"] = torch.tensor([0, 1])
  torch.save(content, file)
  again = StartStates.load(file, get_test_device(), Table())
  assert again.kind.tolist() == [KINDS.index("in_hand"), KINDS.index("real")]


def test_a_library_from_before_tables_were_turned_has_square_ones(
  held, tmp_path
) -> None:
  file = tmp_path / "states.pt"
  held[0].save(file)
  content = torch.load(file, weights_only=True)
  assert content["values"].pop("layout/table_turn").abs().max() > 0.01
  assert content["values"].pop("layout/table_aside").abs().max() > 0.01
  torch.save(content, file)

  again = StartStates.load(file, get_test_device(), Table())

  assert again.values.keys() == held[0].values.keys()
  assert not again.values["layout/table_turn"].any()
  assert not again.values["layout/table_aside"].any()


def test_a_file_without_names_is_refused(held, tmp_path) -> None:
  torch.save(held[0].values, tmp_path / "old.pt")
  with pytest.raises(ValueError, match="kinds"):
    StartStates.load(tmp_path / "old.pt", get_test_device(), Table())
