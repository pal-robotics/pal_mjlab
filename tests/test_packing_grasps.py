"""Grasps that hold, also when another robot takes them over."""

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
)
from packing_env import packing_env_cfg
from pal_mjlab.tasks.manipulation.mdp.actions import (
  GripperActionCfg,
  action_target,
  hold_still,
)
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing.make_grasps import (
  GraspMaker,
  add_turned,
  add_way,
  film_grasps,
  grasping_env,
  make_grasps,
)
from pal_mjlab.tasks.manipulation.packing.progress import (
  hand_distance,
  inside,
  packed,
  way_in,
)
from pal_mjlab.tasks.manipulation.packing.starts import (
  KINDS,
  StartSampler,
  StartStates,
  start_at,
)
from pal_mjlab.tasks.manipulation.scenarios.places import facts
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from test_eurobox import unpainted

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

COUNT = 64


@pytest.fixture(scope="module")
def env():
  with unpainted():
    env = grasping_env(COUNT, get_test_device())
  env.reset(seed=0)
  yield env
  env.close()


@pytest.fixture(scope="module")
def maker(env) -> GraspMaker:
  return GraspMaker(env)


@pytest.fixture(scope="module")
def library(maker) -> StartStates:
  states, shares = make_grasps(maker, COUNT, scenes=1)  # as many postures as states
  assert all(0.05 < share <= 1 for share in shares.values())
  return add_turned(maker, add_way(maker, states, COUNT), COUNT)


def _start_all(env, library: StartStates, kind: str) -> int:
  """The first robots are in all states of this kind, one each, and the rest repeat them."""
  rows = (library.kind == KINDS.index(kind)).nonzero()[:, 0]
  # Few boxes fall into the crate: from a tilted hand they do not slide off the fingers.
  assert 0.1 * COUNT < len(rows) <= COUNT, kind
  everyone = torch.arange(COUNT, device=env.device)
  env.reset()
  # In reverse, so that hardly any grasp goes back to the robot that made it.
  start_at(env, everyone, library, rows[(COUNT - 1 - everyone) % len(rows)])
  return len(rows)


def _in_hand(env) -> torch.Tensor:
  """The box from the hand that has it, in that hand's frame."""
  robot = env.scene["robot"]
  hands = robot.find_bodies("gripper_(left|right)_grasping_link")[0]
  poses = robot.data.body_link_pose_w[:, hands]
  away = env.scene["box"].data.root_link_pos_w[:, None] - poses[..., :3]
  local = quat_apply_inverse(poses[..., 3:], away)
  return local[torch.arange(COUNT), local.norm(dim=-1).argmin(1)]


def _wait(env, seconds: float) -> None:
  action = hold_still(env)
  for _ in range(round(seconds / env.step_dt)):
    env.step(action)


@pytest.mark.parametrize("kind", ["in_hand", "over_crate"])
def test_grasps_hold_in_another_robot(env, library, kind) -> None:
  _start_all(env, library, kind)
  before = _in_hand(env)
  assert before.norm(dim=1).max() < 0.10
  _wait(env, 2.0)
  assert (_in_hand(env) - before).norm(dim=1).max() < 0.01
  assert env.scene["robot"].data.projected_gravity_b[:, 2].max() < -0.97


def _side_at_box(env) -> torch.Tensor:
  """The hand that is nearer to the box, 0 for left."""
  robot = env.scene["robot"]
  hands = robot.find_bodies("gripper_(left|right)_grasping_link")[0]
  away = env.scene["box"].data.root_link_pos_w[:, None]
  return (away - robot.data.body_link_pos_w[:, hands]).norm(dim=2).argmin(1)


def test_at_the_box_an_open_hand_is_around_it(env, library) -> None:
  _start_all(env, library, "at_box")
  robot, box = env.scene["robot"], env.scene["box"]
  side = _side_at_box(env)
  assert 0.2 <= (side == 0).float().mean() <= 0.8
  assert action_target(env, "grippers").min() > 0.0699
  assert not (env.scene["box_in_hand"].data.found > 0).any()
  # It lies on one of its long faces.
  up = matrix_from_quat(box.data.root_link_quat_w)[:, 2].abs()
  assert up[:, 0].max() < 1e-3 and up[:, 1:].amax(1).min() > 0.9999
  over = box.data.root_link_pos_w[:, 2] - facts(env)["crate_stands_at"]
  assert torch.allclose(over, _tall(env), atol=1e-3)
  # The fingers point down, and one is as high as the other.
  hands = robot.find_bodies("gripper_(left|right)_grasping_link")[0]
  quat = robot.data.body_link_quat_w[:, hands][torch.arange(COUNT), side]
  axes = matrix_from_quat(quat)[:, 2]
  assert axes[:, 0].max() < -0.49 and axes[:, 1].abs().max() < 0.27


def test_many_open_hands_still_have_to_arrive_at_the_box(env, library) -> None:
  _start_all(env, library, "at_box")
  # Along the fingers, from where they would close to the middle of the box.
  back = library.take(library.kind == KINDS.index("at_box")).values["box/pose"]
  assert len(back) > 0.3 * COUNT
  near = _in_hand(env)[:, 0]
  assert 0.25 < (near > 0.045).float().mean() < 0.75
  assert (near > 0.09).float().mean() > 0.1
  assert near.max() < 0.20


def test_turned_hands_face_the_box_at_every_angle(env, library) -> None:
  number = _start_all(env, library, "turned")
  robot, side = env.scene["robot"], _side_at_box(env)
  hands = robot.find_bodies("gripper_(left|right)_grasping_link")[0]
  quat = robot.data.body_link_quat_w[:, hands][torch.arange(COUNT), side]
  # Between the long side of the box and the plane that the fingers leave free.
  long = matrix_from_quat(env.scene["box"].data.root_link_quat_w)[:, :, 0]
  across = matrix_from_quat(quat)[:, :, 1]
  angle = (long * across).sum(1).abs().clamp(max=1).asin()[:number]
  # About 15 % are in the steepest third. Of so few hands, that can be 6 % by chance.
  assert torch.histc(angle, 3, 0, torch.pi / 2).min() > 0.06 * number
  assert action_target(env, "grippers").min() > 0.0699
  assert 0.06 < _in_hand(env)[:, 0].min() and _in_hand(env)[:, 0].max() < 0.18


@pytest.mark.parametrize("kind", ["near_box", "turned", "at_box", "in_hand"])
def test_hands_at_the_box_stand_still(env, library, kind) -> None:
  """The fingers have 5 to 15 mm of room, so a hand that still sways spoils the start."""
  number = _start_all(env, library, kind)
  box = env.scene["box"].data.root_link_pos_w[:, 2]
  resting = box - _tall(env) - facts(env)["crate_stands_at"] < 0.01
  robot = env.scene["robot"]
  hands = robot.find_bodies("gripper_(left|right)_grasping_link")[0]
  side, everyone = _side_at_box(env), torch.arange(COUNT)
  start = robot.data.body_link_pos_w[:, hands][everyone, side]
  moved = torch.zeros(COUNT, device=env.device)
  for _ in range(50):
    env.step(hold_still(env))
    place = robot.data.body_link_pos_w[:, hands][everyone, side]
    moved = torch.maximum(moved, (place - start).norm(dim=1))
  moved = moved[:number][resting[:number]]
  assert len(moved) > 5
  assert (moved < 0.003).float().mean() > 0.9 and moved.max() < 0.005


def _from_rest(env) -> torch.Tensor:
  """The farthest that any joint of an arm is from its place at a real start, in rad."""
  robot = env.scene["robot"]
  arms = robot.find_joints("arm_.*")[0]
  return (robot.data.joint_pos - robot.data.default_joint_pos)[:, arms].abs().amax(1)


@pytest.mark.parametrize("kind", ["far_from_box", "near_box"])
def test_on_the_way_the_hand_is_open_and_free(env, library, kind) -> None:
  _start_all(env, library, kind)
  place = env.scene["box"].data.root_link_pos_w.clone()
  assert action_target(env, "grippers").min() > 0.0699
  assert not (env.scene["box_in_hand"].data.found > 0).any()
  _wait(env, 2.0)
  assert (env.scene["box"].data.root_link_pos_w - place).norm(dim=1).max() < 0.003
  assert env.scene["robot"].data.projected_gravity_b[:, 2].max() < -0.98


def test_the_kinds_on_the_way_are_bands_of_distance(env, library) -> None:
  """From the box to the nearer hand, each band evenly filled. At the box it is less."""
  number = _start_all(env, library, "near_box")
  near = hand_distance(env)[:number]
  assert near.min() > 0.09 and near.max() < 0.26
  parts = torch.histc(near, 3, 0.10, 0.25) / number
  assert parts.min() > 0.15
  number = _start_all(env, library, "far_from_box")
  far = hand_distance(env)[:number]
  assert far.min() > 0.24
  assert (far < 0.40).float().mean() > 0.2 and (far > 0.50).float().mean() > 0.2
  assert _from_rest(env).min() < 0.4


def test_a_library_can_be_given_the_way_later(maker, library) -> None:
  kinds = [KINDS.index(kind) for kind in ("far_from_box", "near_box")]
  again = add_way(maker, library, 8)
  counts = torch.bincount(again.kind, minlength=len(KINDS))
  before = torch.bincount(library.kind, minlength=len(KINDS))
  assert counts[kinds].tolist() == [8, 8]
  others = [n for n in range(len(KINDS)) if n not in kinds]
  assert torch.equal(counts[others], before[others])


def _comes_along(env) -> torch.Tensor:
  """Raise the body with closed hands. Whether the box leaves the table with its hand."""
  action = hold_still(env)
  action[:, -2:] = -1.0
  for _ in range(40):
    env.step(action)
  height, place = env.scene["box"].data.root_link_pos_w[:, 2].clone(), _in_hand(env)
  action[:, 15] = 1.0  # the height of the body
  for _ in range(40):
    env.step(action)
  # The robot leans while it stretches, so that some hands hardly rise.
  lifted = env.scene["box"].data.root_link_pos_w[:, 2] - height > 0.001
  return lifted & ((_in_hand(env) - place).norm(dim=1) < 0.01)


def test_closing_and_lifting_takes_the_box_along(env, library) -> None:
  """For the hands that are already at the box, without any help of the arm."""
  _start_all(env, library, "at_box")
  at_box = _in_hand(env)[:, 0] < 0.03
  assert at_box.sum() > 10
  assert _comes_along(env)[at_box].float().mean() > 0.9


def test_a_library_can_be_renewed(maker, library) -> None:
  """Everything at the table is made again, and the boxes held in the air stay."""
  again, _ = make_grasps(maker, 24, known=library)
  counts = torch.bincount(again.kind, minlength=len(KINDS))
  assert counts[KINDS.index("at_box")] == counts[KINDS.index("in_hand")] == 24
  old = library.values["box/pose"][library.kind == KINDS.index("in_hand")]
  new = again.values["box/pose"][again.kind == KINDS.index("in_hand")]
  known = (new[:, None] == old).all(2).any(1)
  assert known.sum() >= 18 and not known.all()


def test_a_quarter_of_the_held_boxes_still_rest_on_the_table(env, library) -> None:
  number = _start_all(env, library, "in_hand")
  lowest = env.scene["box"].data.root_link_pos_w[:, 2] - _tall(env)
  over = lowest - facts(env)["crate_stands_at"]
  resting = over < 0.01
  assert 0.15 < resting[:number].float().mean() < 0.35
  assert over.min() > -0.003
  assert _comes_along(env)[resting].all()


def test_a_grasp_is_put_in_different_scenes(maker) -> None:
  grasps, holds = maker.grasp()
  (one, fits), (other, fits_too) = (maker.surround(grasps, "in_hand") for _ in range(2))
  both = holds & fits & fits_too
  assert both.sum() > 0.4 * COUNT
  assert torch.equal(one.values["box/pose"][both], other.values["box/pose"][both])
  assert (one.values["crate/pose"] != other.values["crate/pose"])[both].any(1).all()


def test_both_hands_occur(env, library) -> None:
  _start_all(env, library, "in_hand")
  _wait(env, 0.02)
  touching = env.scene["box_in_hand"].data.found.view(COUNT, 2) > 0
  assert (touching.sum(1) == 1).all()
  assert 0.3 <= touching[:, 0].float().mean() <= 0.7


@pytest.mark.parametrize("kind", KINDS[1 : KINDS.index("own_loose")])
def test_no_box_starts_inside_something(env, library, kind) -> None:
  _start_all(env, library, kind)
  data = env.sim.data
  number = int(data.nacon[0])
  geoms, depth = data.contact.geom[:number], -data.contact.dist[:number]
  box = (geoms == env.scene["box"].indexing.geom_ids[0]).any(1)
  assert box.any()
  robot = torch.isin(geoms, env.scene["robot"].indexing.geom_ids).any(1)
  # The contacts give, those of the fingers more than the others.
  assert (depth < torch.where(robot, 0.0035, 0.002))[box].all()
  # Nor does the robot touch the table or a crate.
  things = [n for n in env.scene.entities if n == "table" or n.startswith("crate")]
  things = torch.cat([env.scene[name].indexing.geom_ids for name in things])
  assert not (robot & torch.isin(geoms, things).any(1)).any()


def test_the_fingers_take_hold_across_their_whole_width(maker) -> None:
  """Held only by a corner, a box works its way out when the arm moves."""
  maker._stand(maker.robot.data.default_joint_pos)
  side = maker.everyone % 2
  maker._put_in_hand(side)
  maker.env.sim.forward()
  hand, box = maker.hand(side), maker.box.data.root_link_pose_w
  for across in (-0.01, 0.0, 0.01):
    point = hand.new_tensor([[-0.015, 0.0, across]]).expand(COUNT, 3)
    point = hand[:, :3] + quat_apply(hand[:, 3:], point)
    local = quat_apply_inverse(box[:, 3:], point - box[:, :3])
    assert (local.abs() <= facts(maker.env)["box_half"] + 1e-4).all()


def test_a_box_against_a_leg_is_noticed(maker) -> None:
  """The legs' own shapes touch each other and the ground, which is no reason to stop."""
  env, robot = maker.env, maker.robot
  maker._stand(robot.data.default_joint_pos)
  assert not maker._touches().any()
  knee = robot.find_bodies("leg_left_femur_link")[0]
  pose = robot.data.body_link_pose_w[:, knee].squeeze(1)
  maker.box.write_root_link_pose_to_sim(pose[:8], maker.everyone[:8])
  env.sim.forward()
  assert maker._touches().nonzero()[:, 0].tolist() == list(range(8))


def test_no_box_hangs_beside_the_table(env, library) -> None:
  """Between the robot and the table there is room for a hand, under the table's top."""
  _start_all(env, library, "in_hand")
  box = env.scene["box"]
  lowest = box.data.root_link_pos_w[:, 2] - _tall(env)
  assert (lowest > facts(env)["crate_stands_at"] - 0.003).all()


def _tall(env) -> torch.Tensor:
  """From the box's centre to its lowest corner."""
  up = matrix_from_quat(env.scene["box"].data.root_link_quat_w)[:, 2]
  return (up.abs() * facts(env)["box_half"]).sum(1)


def test_over_the_crate_there_is_little_way_left(env, library) -> None:
  _start_all(env, library, "over_crate")
  assert way_in(env).max() < 0.15
  assert not inside(env).any()


def test_inside_it_lies_still_and_free(env, library) -> None:
  _start_all(env, library, "inside")
  start = env.scene["box"].data.root_link_pos_w.clone()
  assert inside(env).all()
  _wait(env, 1.0)
  assert inside(env).all()
  assert not (env.scene["box_in_hand"].data.found > 0).any()
  # A box that stands on its edge against a wall may still topple, but stays inside.
  moved = (env.scene["box"].data.root_link_pos_w - start).norm(dim=1)
  assert (moved < 0.005).float().mean() > 0.9


def test_grasps_hold_after_the_reset_of_a_training(library, tmp_path) -> None:
  """There mjlab itself finishes the scene and resets the actions, after the events."""
  library.save(tmp_path / "library.pt")
  cfg = packing_env_cfg(COUNT)
  cfg.actions["grippers"] = GripperActionCfg()
  cfg.terminations["packed"] = TerminationTermCfg(func=packed, time_out=True)
  cfg.events["starts"] = EventTermCfg(
    func=StartSampler,
    mode="reset",
    params={"scenario": Table(), "library": str(tmp_path / "library.pt")},
  )
  with unpainted():
    env = ManagerBasedRlEnv(cfg, get_test_device())
  env.reset(seed=0)
  kind = env.event_manager.get_term_cfg("starts").func.kind
  held = (kind == KINDS.index("in_hand")) | (kind == KINDS.index("over_crate"))
  assert held.sum() > 4  # one of many kinds
  before = _in_hand(env)[held]
  _wait(env, 2.0)
  slips = (_in_hand(env)[held] - before).norm(dim=1)
  env.close()
  assert slips.max() < 0.01


def test_the_film_shows_them_move(maker, tmp_path) -> None:
  from moviepy import VideoFileClip

  grasps, holds = maker.grasp()
  film_grasps(maker, grasps.take(holds), tmp_path / "grasps.mp4", 1, 2)
  with VideoFileClip(str(tmp_path / "grasps.mp4")) as film:
    assert film.size == [2 * 240, 240]
    assert film.duration == pytest.approx(2.5, abs=0.1)
    first, last = (film.get_frame(t).astype(float) for t in (0.0, 0.6))
  assert abs(first - last).mean() > 1
