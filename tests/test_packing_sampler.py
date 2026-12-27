"""Which start an episode gets."""

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from packing_env import packing_env_cfg
from pal_mjlab.tasks.manipulation.mdp.actions import GripperActionCfg, hold_still
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing.progress import packed
from pal_mjlab.tasks.manipulation.packing.starts import (
  KINDS,
  RecentSuccess,
  StartSampler,
  StartStates,
  keep_moments,
  shares_of_kinds,
)
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from test_eurobox import unpainted

ALL = torch.ones(len(KINDS), dtype=torch.bool)


def _success(default: float, **others: float) -> torch.Tensor:
  return torch.tensor([others.get(kind, default) for kind in KINDS])


@pytest.mark.parametrize("success", [0.0, 0.1, 0.5, 2 / 3, 1.0])
def test_real_starts_never_go_under_a_fifth(success) -> None:
  shares = shares_of_kinds(_success(success), ALL)
  assert shares[0] >= 0.2
  assert (shares >= 0).all()
  assert shares.sum().item() == pytest.approx(1.0)


def test_all_real_when_it_is_mastered() -> None:
  shares = shares_of_kinds(_success(0.5, real=1.0), ALL)
  assert shares.tolist() == [1.0] + [0.0] * (len(KINDS) - 1)


def test_prefers_two_in_three() -> None:
  success = _success(0.0, real=0.0, in_hand=0.3, over_crate=2 / 3, inside=1.0)
  shares = dict(zip(KINDS, shares_of_kinds(success, ALL).tolist(), strict=True))
  assert shares["over_crate"] == max(v for k, v in shares.items() if k != "real")
  # What still fails is worth much more than what is as good as mastered.
  assert shares["over_crate"] > shares["in_hand"] > 10 * shares["inside"] > 0


def test_what_still_fails_gets_half_of_the_best() -> None:
  """With 4 % each, the starts ahead of the policy were still at 2 to 5 % after 700 updates."""
  success = _success(1.0, real=0.0, near_box=0.0, at_box=2 / 3)
  shares = dict(zip(KINDS, shares_of_kinds(success, ALL).tolist(), strict=True))
  assert shares["near_box"] == pytest.approx(shares["at_box"] / 2, rel=0.05)


def test_own_moments_get_at_most_a_quarter_of_the_rest() -> None:
  own = torch.tensor([kind.startswith("own") for kind in KINDS])
  shares = shares_of_kinds(_success(0.0, own_held=2 / 3, own_over=2 / 3), ALL)
  assert shares[own].sum().item() == pytest.approx(0.25 * 0.8)
  assert shares[KINDS.index("own_held")] == shares[KINDS.index("own_over")]
  # They need not get that much.
  shares = shares_of_kinds(
    _success(2 / 3, own_loose=0.0, own_held=0.0, own_over=0.0), ALL
  )
  assert shares[own].sum() < 0.24 * 0.8


def test_own_moments_do_without_a_library() -> None:
  stored = torch.tensor([kind == "real" or kind.startswith("own") for kind in KINDS])
  shares = shares_of_kinds(_success(0.0), stored)
  assert shares[0].item() == pytest.approx(0.2)
  assert shares.sum().item() == pytest.approx(1.0)


def test_the_front_gets_most_episodes() -> None:
  """As the second review worked it out, for the training of 2026-12-23, 23:20. Before,
  the moments over the crate got 42 % of the episodes, and the first three kinds 13 %."""
  success = {
    **{"far_from_box": 0.01, "near_box": 0.01, "at_box": 0.4, "in_hand": 0.95},
    **{"over_crate": 0.99, "inside": 1.0, "own_held": 0.35, "own_over": 0.7},
  }
  stored = torch.tensor([kind != "turned" for kind in KINDS])  # which came later
  shares = shares_of_kinds(_success(0.0, **success), stored)[stored].tolist()
  wanted = [0.2, 0.156, 0.156, 0.269, 0.007, 0.006, 0.006, 0.044, 0.075, 0.081]
  assert shares == pytest.approx(wanted, abs=0.001)


def test_works_before_there_are_own_moments() -> None:
  stored = torch.tensor([not kind.startswith("own") for kind in KINDS])
  shares = shares_of_kinds(_success(0.5), stored)
  assert shares[~stored].tolist() == [0.0] * 3
  assert (shares[stored] > 0.05).all()
  assert shares.sum().item() == pytest.approx(1.0)
  only_real = torch.arange(len(KINDS)) == 0
  assert shares_of_kinds(_success(0.0), only_real).tolist() == [1.0] + [0.0] * (
    len(KINDS) - 1
  )


def test_success_is_that_of_the_last_episodes() -> None:
  recent = RecentSuccess(episodes=500, device="cpu")
  assert recent.mean().tolist() == [0.5] * len(KINDS)
  kind = torch.tensor([0, 0, 0, 0, 3])
  recent.add(kind, torch.tensor([True, False, False, False, True]))
  assert recent.mean()[[0, 1, 3]].tolist() == [0.25, 0.5, 1.0]
  # More at once than it remembers, and some that belong to no kind.
  kind = torch.tensor([1, -1]).repeat(700)
  recent.add(kind, torch.arange(1400) >= 1000)
  assert recent.mean()[1].item() == pytest.approx(200 / 500)
  assert recent.mean()[[0, 3]].tolist() == [0.25, 1.0]
  recent.add(torch.full((250,), 1), torch.zeros(250, dtype=torch.bool))
  assert recent.mean()[1].item() == pytest.approx(200 / 500)
  recent.add(torch.full((250,), 1), torch.zeros(250, dtype=torch.bool))
  assert recent.mean()[1].item() == pytest.approx(0.0)


ROBOTS, OWN, STEPS = 32, 48, 10
FIRST_OWN = KINDS.index("own_loose")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
  """Episodes of 10 steps, with a library that is nothing but other real starts."""
  if not STORED_CONTROLLERS.is_dir():
    pytest.skip("needs pal_kangaroo_policies")
  file = tmp_path_factory.mktemp("starts") / "library.pt"
  cfg = packing_env_cfg(ROBOTS)
  cfg.actions["grippers"] = GripperActionCfg()
  cfg.terminations["packed"] = TerminationTermCfg(func=packed, time_out=True)
  cfg.episode_length_s = STEPS * 0.02
  with unpainted():
    env = ManagerBasedRlEnv(cfg, get_test_device())
    env.reset(seed=0)
    everyone = torch.arange(ROBOTS, device=env.device)
    StartStates.capture(env, everyone, 1 + everyone % (FIRST_OWN - 1)).save(file)
    env.close()
    cfg.events["starts"] = EventTermCfg(
      func=StartSampler,
      mode="reset",
      params={"scenario": Table(), "library": str(file), "own": OWN},
    )
    cfg.events["moments"] = EventTermCfg(
      func=keep_moments, mode="step", params={"sampler": "starts"}
    )
    env = ManagerBasedRlEnv(cfg, get_test_device())
  yield env
  env.close()


def _sampler(env) -> StartSampler:
  return env.event_manager.get_term_cfg("starts").func


def _steps(env, number: int) -> None:
  for _ in range(number):
    env.step(hold_still(env))


def test_episodes_start_at_the_stored_states(env) -> None:
  env.reset()
  sampler, kinds = _sampler(env), []
  library = sampler.states.values["box/pose"][:ROBOTS]
  for _ in range(10):
    env.reset()
    kinds.append(sampler.kind.clone())
    place = env.scene["box"].data.root_link_pose_w.clone()
    place[:, :3] -= env.scene.env_origins
    away = (place[:, None] - library).norm(dim=2)
    known = away.amin(1) < 1e-4
    assert torch.equal(known, sampler.kind > 0)
  counts = torch.bincount(torch.cat(kinds), minlength=len(KINDS))
  assert (
    counts[FIRST_OWN:].sum() == 0
  )  # The robots did not live long enough to have moments.
  assert (counts[:FIRST_OWN] > 0.02 * counts.sum()).all()


def test_moments_of_their_own_come_in_and_the_oldest_go(env) -> None:
  env.reset()
  sampler = _sampler(env)
  _steps(env, 3 * STEPS)
  own = sampler.states.kind[ROBOTS:]
  assert len(own) == OWN
  assert (own >= FIRST_OWN).all()
  before = sampler.states.values["robot/pose"][ROBOTS:].clone()
  _steps(env, 3 * STEPS)
  after = sampler.states.values["robot/pose"][ROBOTS:]
  assert (before != after).any(1).all()
  assert (sampler.kind >= FIRST_OWN).any()
  log = env.extras["log"]
  assert {f"Starts/share_{kind}" for kind in KINDS} < set(log)
  assert {f"Starts/success_{kind}" for kind in KINDS} < set(log)


def test_failed_states_are_not_kept(env) -> None:
  env.reset()
  robot, box = env.scene["robot"], env.scene["box"]
  lying = robot.data.root_link_pose_w[:8].clone()
  lying[:, 3:] = lying.new_tensor([0.5**0.5, 0.0, 0.5**0.5, 0.0])
  gone = box.data.root_link_pose_w[8:16].clone()
  gone[:, 2] = 0.3
  numbers = torch.arange(16, device=env.device)
  _sampler(env).states.kind[ROBOTS:] = 0
  for _ in range(3 * STEPS):
    robot.write_root_link_pose_to_sim(lying, numbers[:8])
    box.write_root_link_pose_to_sim(gone, numbers[8:])
    _steps(env, 1)
  states = _sampler(env).states
  own = states.take((states.kind >= FIRST_OWN).nonzero()[:, 0])
  assert len(own) > 16
  height = own.values["box/pose"][:, 2] - own.values["layout/table_height"]
  assert height.min() > -0.1
  w, x, y, z = own.values["robot/pose"][:, 3:7].unbind(1)
  assert (1 - 2 * (x**2 + y**2)).min() > 0.5


def test_success_counts_for_the_kind_that_the_episode_started_as(env) -> None:
  env.reset()
  sampler = _sampler(env)
  sampler.success = RecentSuccess(500, env.device)
  _steps(env, STEPS - 1)
  kinds = sampler.kind.clone()
  # The box of those that started in the hand is done, for the second that it takes.
  done = "pal_mjlab.tasks.manipulation.packing.progress.done"
  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(done, lambda env: kinds == KINDS.index("in_hand"))
    for _ in range(50):
      env.termination_manager.get_term_cfg("packed").func(env)
    _steps(env, 1)
  present = torch.bincount(kinds, minlength=len(KINDS)) > 0
  wanted = torch.where(present, 0.0, 0.5)
  wanted[KINDS.index("in_hand")] = 1.0
  assert sampler.success.mean().tolist() == wanted.tolist()


def test_broken_states_are_not_kept(env) -> None:
  """NaN is neither fallen nor lost nor done, and would break all that start from it."""
  env.reset()
  robot, sampler = env.scene["robot"], _sampler(env)
  sampler.states.kind[ROBOTS:] = 0
  broken = torch.arange(16, device=env.device)
  speeds = torch.full((16, robot.num_joints), torch.nan, device=env.device)
  for _ in range(3 * STEPS):
    robot.write_joint_velocity_to_sim(speeds, env_ids=broken)
    _steps(env, 1)
  own = sampler.states.take(sampler.states.kind >= FIRST_OWN)
  assert len(own) > 16
  assert own.are_finite().all()
