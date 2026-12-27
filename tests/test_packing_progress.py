"""How far a box is on its way into the crate, on boxes that are put there by hand."""

import math

import pytest
import torch
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul
from packing_env import build_at_the_table, layout_at_the_table, make_packing_env
from pal_mjlab.tasks.manipulation.eurobox.shape import FLOOR, INNER_LENGTH, INNER_WIDTH
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import progress
from pal_mjlab.tasks.manipulation.packing.progress import (
  IN_VIEW_WEIGHT,
  STAGES,
  box_lost,
  bring,
  crate_lost,
  crate_push,
  done,
  fallen,
  hand_distance,
  held,
  in_view,
  inside,
  loose_speed,
  packed,
  packing_reward,
  reach,
  stages,
  touched,
  way_in,
)
from pal_mjlab.tasks.manipulation.packing.scene import (
  crate_height,
  crate_pose,
)
from pal_mjlab.tasks.manipulation.scenarios.table import TableRanges
from pal_mjlab.tasks.manipulation.scenarios.table.scene import (
  CRATE_ENTITIES,
  CRATE_HEIGHTS,
)

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

NUM_ENVS = 4
TABLE = 0.75
HALF_BOX = 0.025
"""Of the box's height, as it lies."""


@pytest.fixture(scope="module")
def world():
  """Four robots with the four crates, one each, on the same table."""
  ranges = TableRanges(
    table_height=(TABLE, TABLE),
    box_short=(2 * HALF_BOX, 2 * HALF_BOX),
    box_long=(0.1, 0.1),
  )
  env = make_packing_env(NUM_ENVS, ranges)
  yield env
  env.close()


@pytest.fixture
def env(world):
  world.reset(seed=0)
  layout = layout_at_the_table(world)
  layout["crate"] = torch.arange(NUM_ENVS, device=world.device)
  box = _pose(world, (0.3, 0.5, TABLE + HALF_BOX))
  build_at_the_table(
    world, layout["crate"], layout, box, _pose(world, (0.6, 0.0, TABLE))
  )
  _look(world)
  return world


def _pose(env, place, turn: float = 0.0) -> torch.Tensor:
  """(n, 7) from the robot's origin. `place` is one for all or (n, 3)."""
  place = torch.as_tensor(place, device=env.device, dtype=torch.float32)
  angles = torch.tensor([[0.0], [0.0], [turn]], device=env.device)
  quat = quat_from_euler_xyz(*angles)
  return torch.cat([place.expand(NUM_ENVS, 3), quat.expand(NUM_ENVS, 4)], 1)


def _look(env) -> None:
  env.sim.forward()
  env.scene.update(0.0)


def _put(env, name: str, pose: torch.Tensor) -> None:
  pose = pose.clone()
  pose[:, :3] += env.scene.env_origins
  env.scene[name].write_root_link_pose_to_sim(pose)
  _look(env)


def _put_in_crate(env, x: float, y: float, z: torch.Tensor | float) -> None:
  """Put the box's centre at a place in the crate's own axes."""
  crate = crate_pose(env)
  place = torch.zeros((NUM_ENVS, 3), device=env.device)
  place[:, 0], place[:, 1], place[:, 2] = x, y, z
  pose = torch.cat([crate[:, :3] + quat_apply(crate[:, 3:], place), crate[:, 3:]], 1)
  env.scene["box"].write_root_link_pose_to_sim(pose)
  _look(env)


def _put_hand_on_box(env, side: str = "left", away: float = 0.0) -> None:
  """Move the whole robot, so that its hand is where the box is."""
  robot = env.scene["robot"]
  hand = robot.find_bodies(f"gripper_{side}_grasping_link")[0][0]
  way = env.scene["box"].data.root_link_pos_w - robot.data.body_link_pos_w[:, hand]
  pose = robot.data.root_link_pose_w.clone()
  pose[:, :3] += way
  pose[:, 2] += away
  robot.write_root_link_pose_to_sim(pose)
  _look(env)


def _put_finger_in_box(env) -> None:
  robot = env.scene["robot"]
  tip = robot.find_bodies("gripper_left_fingertip_left_link")[0][0]
  way = env.scene["box"].data.root_link_pos_w - robot.data.body_link_pos_w[:, tip]
  pose = robot.data.root_link_pose_w.clone()
  pose[:, :3] += way
  robot.write_root_link_pose_to_sim(pose)
  _look(env)


LYING = FLOOR + HALF_BOX


@pytest.mark.parametrize("turn", [0.0, 37.0])
def test_inside(env, turn) -> None:
  crate = _pose(env, (0.6, 0.0, TABLE), turn * torch.pi / 180)
  names = ("crate_120", "crate_170", "crate_240", "crate_320")
  crate[:, :3] += env.scene.env_origins
  for number, name in enumerate(names):
    env.scene[name].write_root_link_pose_to_sim(
      crate[number : number + 1], torch.tensor([number], device=env.device)
    )
  _look(env)
  rim = crate_height(env)

  _put_in_crate(env, 0, 0, LYING)
  assert inside(env).all()
  _put_in_crate(env, INNER_LENGTH / 2 - 0.03, INNER_WIDTH / 2 - 0.03, LYING)
  assert inside(env).all()
  # On the edge of the wall, and leaning on it with its centre just in the opening.
  _put_in_crate(env, 0, INNER_WIDTH / 2 + 0.008, rim + HALF_BOX)
  assert not inside(env).any()
  _put_in_crate(env, 0, INNER_WIDTH / 2 - 0.02, rim)
  assert not inside(env).any()
  # Beside it, as high as inside.
  _put_in_crate(env, 0, INNER_WIDTH / 2 + 0.1, LYING)
  assert not inside(env).any()
  _put_in_crate(env, INNER_LENGTH / 2 + 0.1, 0, LYING)
  assert not inside(env).any()
  # Over it.
  _put_in_crate(env, 0, 0, rim + 0.1)
  assert not inside(env).any()


def test_a_box_that_leans_on_the_rim_is_not_inside(env) -> None:
  """Its centre is under the rim, but by less than a quarter of its height."""
  tilt = torch.tensor([[0.6], [0.0], [0.0]], device=env.device)
  quat = quat_from_euler_xyz(*tilt).expand(NUM_ENVS, 4)
  _put_in_crate(env, 0, INNER_WIDTH / 2 - 0.03, crate_height(env) - 0.005)
  pose = env.scene["box"].data.root_link_pose_w.clone()
  pose[:, 3:] = quat_mul(pose[:, 3:], quat)
  env.scene["box"].write_root_link_pose_to_sim(pose)
  _look(env)

  assert not inside(env).any()


def _tip_crate(env, degrees: float, pivot: float = 0.0) -> None:
  """Turn the crate about its long lower edge, which stays where it is."""
  crate = crate_pose(env).clone()
  angle = torch.tensor([[math.radians(degrees)], [0.0], [0.0]], device=env.device)
  turn = quat_mul(crate[:, 3:], quat_from_euler_xyz(*angle).expand(NUM_ENVS, 4))
  edge = torch.zeros((NUM_ENVS, 3), device=env.device)
  edge[:, 1] = pivot
  crate[:, :3] += quat_apply(crate[:, 3:], edge) - quat_apply(turn, edge)
  crate[:, 3:] = turn
  for number, name in enumerate(CRATE_ENTITIES):
    rows = torch.tensor([number], device=env.device)
    env.scene[name].write_root_link_pose_to_sim(crate[rows], rows)
  _look(env)


@pytest.mark.parametrize("degrees", [180.0, 90.0, 45.0, 25.0])
def test_nothing_is_inside_a_crate_that_does_not_stand(env, degrees) -> None:
  """Upside down over the box, on its side, or leaning."""
  _tip_crate(env, degrees)
  _put_in_crate(env, 0, 0, LYING)
  assert not inside(env).any() and not done(env).any()


def test_a_crate_that_leans_a_little_still_counts(env) -> None:
  _tip_crate(env, 15.0)
  _put_in_crate(env, 0, 0, LYING)
  assert inside(env).all()


def test_a_box_under_the_crate_has_the_whole_way_to_go(env) -> None:
  _put_in_crate(env, 0, 0, HALF_BOX)
  crate = crate_pose(env).clone()
  crate[:, 2] += crate_height(env)
  upside_down = torch.tensor([[math.pi], [0.0], [0.0]], device=env.device)
  crate[:, 3:] = quat_from_euler_xyz(*upside_down).expand(NUM_ENVS, 4)
  for number, name in enumerate(CRATE_ENTITIES):
    rows = torch.tensor([number], device=env.device)
    env.scene[name].write_root_link_pose_to_sim(crate[rows], rows)
  _look(env)
  assert (way_in(env) > crate_height(env)).all()


@pytest.mark.parametrize("side", [1, -1])
def test_tipping_the_crate_earns_nothing(env, side) -> None:
  """Towards the box, 15 cm in front of it, or away from it."""
  _put_in_crate(env, 0, -(INNER_WIDTH / 2 + 0.15), HALF_BOX)
  before = bring(env)
  tipped = 0.0
  for _ in range(5):
    _tip_crate(env, side * 15.0, -side * 0.2)
    tipped += 15.0
    assert (bring(env) <= before + 1e-4).all(), tipped


def test_a_crate_that_lies_or_fell_off_the_table_is_lost(env) -> None:
  assert not crate_lost(env).any()
  _tip_crate(env, 45.0)
  assert not crate_lost(env).any()
  _tip_crate(env, 30.0)
  assert crate_lost(env).all()


def test_way_in_has_no_jumps(env) -> None:
  """From the table over the long wall to the floor of the crate, in steps of 1 mm."""
  rim, start = crate_height(env), INNER_WIDTH / 2 + 0.25
  up = torch.arange(0, 0.45, 0.001)
  across = torch.arange(0, start, 0.001)
  top = HALF_BOX + 0.45
  path = [(start, HALF_BOX + z) for z in up] + [(start - y, top) for y in across]
  path += [(0.0, top - z) for z in torch.arange(0, top - LYING, 0.001)]
  left = []
  for y, z in path:
    _put_in_crate(env, 0, float(y), float(z))
    left.append(way_in(env))
  left = torch.stack(left)

  assert left.diff(dim=0).abs().max() < 1.5e-3
  assert (left[-1] == 0).all()
  over = len(up)
  assert (left[over:].diff(dim=0) <= 1e-6).all(), "it grows on the way in"
  # The way up pays until the box is 8 cm over the rim.
  for number, height in enumerate(rim.tolist()):
    rising = round(1000 * (height + 0.08 - HALF_BOX)) - 2
    assert (left[:rising, number].diff() < 0).all()


def test_way_in_is_the_way_over_the_rim(env) -> None:
  rim = crate_height(env)
  _put_in_crate(env, 0, INNER_WIDTH / 2 + 0.2, HALF_BOX)
  clear = rim + 0.08
  assert torch.allclose(way_in(env), clear - HALF_BOX + 0.2 + 0.08, atol=1e-4)
  _put_in_crate(env, 0, 0, rim + 0.05)
  assert torch.allclose(way_in(env), torch.full_like(rim, 0.05), atol=1e-4)


@pytest.mark.parametrize("beside", [0.1, 0.25, 0.4])
def test_lifting_pays(env, beside) -> None:
  _put_in_crate(env, 0, INNER_WIDTH / 2 + beside, HALF_BOX)
  before = bring(env)
  _put_in_crate(env, 0, INNER_WIDTH / 2 + beside, HALF_BOX + 0.05)
  assert (bring(env) - before).min() >= 0.01


def test_letting_go_pays(env) -> None:
  _put_in_crate(env, 0, 0, LYING)
  free = packing_reward(env)
  _put_hand_on_box(env, away=0.3)
  assert not touched(env).any()
  far = packing_reward(env)
  _put_finger_in_box(env)
  assert touched(env).all()

  assert torch.allclose(free, far) and torch.allclose(free, torch.full_like(free, 4.0))
  assert (packing_reward(env) < free - 1).all()


def _held_with(env, monkeypatch, newtons: float) -> torch.Tensor:
  """The reward of a box inside that a gripper touches with this force."""
  _put_in_crate(env, 0, 0, LYING)
  _put_finger_in_box(env)
  assert touched(env).all()
  force = torch.full((NUM_ENVS,), newtons, device=env.device)
  monkeypatch.setattr(progress, "grip", lambda _: force)
  return packing_reward(env)


def test_every_bit_of_loosening_pays(env, monkeypatch) -> None:
  """A closed gripper presses with up to 150 N, and loses 5.3 N a step as it opens."""
  forces = (190.0, 150.0, 144.7, 110.0, 70.0, 35.0, 5.3, 0.0)
  rewards = torch.stack([_held_with(env, monkeypatch, force) for force in forces])
  assert torch.allclose(rewards[:2], torch.full_like(rewards[:2], 2.0))
  assert (rewards[1:].diff(dim=0) > 0.03).all()


def test_a_hand_that_only_touches_is_not_worth_staying_for(env, monkeypatch) -> None:
  """A quarter less than letting go, for as long as it lasts, and never done."""
  staying = _held_with(env, monkeypatch, 0.0)
  assert not done(env).any() and not stages(env)[:, STAGES.index("done")].any()
  env.scene["robot"].write_root_link_pose_to_sim(
    _pose(env, (-1.0, 0, 0.906)) + _origin(env)
  )
  _look(env)
  assert done(env).all()
  assert torch.allclose(packing_reward(env), torch.full_like(staying, 4.0))
  assert (staying <= 3.0).all()


def test_loosening_pays_only_inside(env, monkeypatch) -> None:
  _put_finger_in_box(env)
  rewards = []
  for newtons in (150.0, 0.0):
    force = torch.full((NUM_ENVS,), newtons, device=env.device)
    monkeypatch.setattr(progress, "grip", lambda _, force=force: force)
    rewards.append(packing_reward(env))
  assert not inside(env).any() and torch.equal(*rewards)


def test_later_stages_pay_more(env) -> None:
  rim = crate_height(env)
  waiting = packing_reward(env)
  _put_hand_on_box(env)
  at_box = packing_reward(env)
  _put_in_crate(env, 0, 0, rim + 0.08)
  _put_hand_on_box(env)
  over = packing_reward(env)
  _put_in_crate(env, 0, 0, LYING)
  _put_finger_in_box(env)
  still_held = packing_reward(env)
  env.scene["robot"].write_root_link_pose_to_sim(
    _pose(env, (-1.0, 0, 0.906)) + _origin(env)
  )
  _look(env)
  finished = packing_reward(env)

  stages = torch.stack([waiting, at_box, over, still_held, finished])
  assert (stages.diff(dim=0) > IN_VIEW_WEIGHT).all(), "looking pays more than going on"


def _origin(env) -> torch.Tensor:
  return torch.nn.functional.pad(env.scene.env_origins, (0, 4))


def test_hand_distance_is_to_the_nearer_hand(env) -> None:
  for side in ("left", "right"):
    _put_hand_on_box(env, side, away=0.07)
    assert torch.allclose(
      hand_distance(env), torch.full((NUM_ENVS,), 0.07).to(env.device)
    )


def test_reaching_pays_from_the_start_on(env) -> None:
  """10 cm nearer are worth 0.03 as far away as the hands are at a start, and the last
  5 cm, from beside the box to around it, are worth 0.2."""

  def at(metres: float) -> torch.Tensor:
    _put_hand_on_box(env, away=metres)
    return reach(env)

  assert (at(0.5) - at(0.6)).min() > 0.03
  assert (at(0.01) - at(0.06)).min() > 0.2


def _press_with(env, monkeypatch, fingers: tuple[float, ...]) -> None:
  """As if the left gripper's two fingers and the right one's pressed on the box so."""
  force = torch.zeros((NUM_ENVS, 4, 4, 3), device=env.device)
  force[..., 1] = torch.tensor(fingers, device=env.device)[:, None]
  sensor = env.scene["grip_on_box"]
  monkeypatch.setattr(sensor.data, "force_history", force)


@pytest.mark.parametrize(
  ("fingers", "holds"),
  [
    ((0, 0, 0, 0), False),
    ((30, 0, 0, 0), False),
    ((0, 30, 30, 0), False),  # one finger of each hand
    ((30, 30, 0, 0), True),
    ((0, 0, 5, 5), True),
  ],
)
def test_a_box_is_held_between_the_fingers_of_one_hand(
  env, monkeypatch, fingers, holds
) -> None:
  _press_with(env, monkeypatch, fingers)
  assert (held(env) == holds).all()


def test_only_a_box_that_moves_without_being_held_costs(env, monkeypatch) -> None:
  velocity = torch.zeros((NUM_ENVS, 6), device=env.device)
  env.scene["box"].write_root_link_velocity_to_sim(velocity)
  _look(env)
  assert (loose_speed(env) == 0).all()

  velocity[:, :3] = torch.tensor([0.3, 0.0, -0.4])
  env.scene["box"].write_root_link_velocity_to_sim(velocity)
  _look(env)
  torch.testing.assert_close(loose_speed(env), torch.full_like(velocity[:, 0], 0.5))
  _press_with(env, monkeypatch, (30, 0, 0, 0))  # a finger that pushes it
  torch.testing.assert_close(loose_speed(env), torch.full_like(velocity[:, 0], 0.5))
  _press_with(env, monkeypatch, (30, 30, 0, 0))
  assert (loose_speed(env) == 0).all()


def test_a_fall_costs_its_height(env) -> None:
  """Added up over the steps, whatever the box weighs."""
  _put(env, "box", _pose(env, (0.45, 0.5, TABLE + HALF_BOX + 0.15)))
  metres = torch.zeros(NUM_ENVS, device=env.device)
  for _ in range(15):  # 0.3 s, of which it falls for 0.17 s
    env.step(torch.zeros(env.action_manager.action.shape, device=env.device))
    metres += loose_speed(env) * env.step_dt
  assert ((metres > 0.12) & (metres < 0.2)).all(), metres


def test_pushing_the_crate_costs_from_the_first_newton_on(env, monkeypatch) -> None:
  def push(entity: str, left: float, right: float) -> torch.Tensor:
    sensor = env.scene[f"arm_on_{entity}"]
    force = torch.zeros((NUM_ENVS, 2, 4, 3), device=env.device)
    force[:, 0, 1, 2], force[:, 1, 2, 0] = left, right  # at single physics steps
    with monkeypatch.context() as patch:
      patch.setattr(sensor.data, "force_history", force)
      return crate_push(env)

  assert (crate_push(env) == 0).all()
  for name in CRATE_ENTITIES:
    torch.testing.assert_close(
      push(name, 25, 0), torch.full((NUM_ENVS,), 0.25, device=env.device)
    )
  torch.testing.assert_close(push("crate_240", 25, 50), 3 * push("crate_240", 25, 0))
  assert (push("crate_240", 100, 0) == 1).all()
  assert (push("crate_240", 400, 900) == 2).all()  # no more than both arms at 100 N
  assert (push("table", 80, 80) == 0).all()


def test_in_view(env) -> None:
  robot = env.scene["robot"]
  _put(env, "box", _pose(env, (0.6, 0.0, TABLE + HALF_BOX)))
  assert (in_view(env) == 1).all()
  _put(env, "box", _pose(env, (0.3, 0.0, TABLE + HALF_BOX)))
  assert (in_view(env) == 0).all()
  robot.write_root_link_pose_to_sim(_pose(env, (0, 0, 0.62)) + _origin(env))
  _look(env)
  assert (in_view(env) == 1).all()
  _put(env, "box", _pose(env, (-0.6, 0.0, TABLE + HALF_BOX)))
  assert (in_view(env) == 0).all()
  # The robot has turned its back to the crate.
  _put_in_crate(env, 0, 0, LYING)
  behind = _pose(env, (0, 0, 0.906), torch.pi) + _origin(env)
  robot.write_root_link_pose_to_sim(behind)
  _look(env)
  assert (in_view(env) == 1).all()


def test_packed_needs_a_whole_second(env) -> None:
  term = packed(TerminationTermCfg(func=packed, time_out=True), env)
  _put_in_crate(env, 0, 0, LYING)
  assert done(env).all()

  assert not any(term(env).any() for _ in range(49))
  assert term(env).all()

  term.reset(torch.tensor([1], device=env.device))
  assert term(env).tolist() == [True, False, True, True]

  _put_finger_in_box(env)
  assert not term(env).any()
  env.scene["robot"].write_root_link_pose_to_sim(
    _pose(env, (-1.0, 0, 0.906)) + _origin(env)
  )
  _look(env)
  assert not any(term(env).any() for _ in range(49))
  assert term(env).all()


def test_failures(env) -> None:
  assert not fallen(env).any() and not box_lost(env).any()
  ids = torch.tensor([0], device=env.device)
  lying = _pose(env, (0, 0, 0.8))
  lying[:, 3:] = quat_from_euler_xyz(
    *torch.tensor([[1.1], [0.0], [0.0]], device=env.device)
  )
  env.scene["robot"].write_root_link_pose_to_sim((lying + _origin(env))[:1], ids)
  low = _pose(env, (0, 0, 0.45)) + _origin(env)
  env.scene["robot"].write_root_link_pose_to_sim(low[1:2], ids + 1)
  place = _pose(env, (0.3, 0.5, TABLE - 0.09)) + _origin(env)
  env.scene["box"].write_root_link_pose_to_sim(place[2:3], ids + 2)
  place[:, 2] -= 0.02
  env.scene["box"].write_root_link_pose_to_sim(place[3:], ids + 3)
  _look(env)

  assert not crate_lost(env).any()
  crate = _pose(env, (0.6, 0.0, TABLE - 0.11)) + _origin(env)
  env.scene["crate_120"].write_root_link_pose_to_sim(crate[:1], ids)
  _look(env)
  assert crate_lost(env).tolist() == [True, False, False, False]

  assert fallen(env).tolist() == [True, True, False, False]
  assert box_lost(env).tolist() == [False, False, False, True]


def test_everything_is_one_number_per_robot(env) -> None:
  names = ("inside", "way_in", "hand_distance", "touched", "reach", "bring", "done")
  names += ("packing_reward", "in_view", "fallen", "box_lost", "grip", "letting_go")
  names += ("held", "loose_speed", "crate_push")
  for name in names:
    assert getattr(progress, name)(env).shape == (NUM_ENVS,), name
  assert len(CRATE_HEIGHTS) == NUM_ENVS
