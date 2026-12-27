"""A task in other scenarios than its first: one from outside the library, several at once, and
going on elsewhere with what was learned."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import pytest
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_runner_cls
from pal_mjlab.tasks import manipulation
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import TASK, task_name
from pal_mjlab.tasks.manipulation.packing.env_cfg import packing_env_cfg
from pal_mjlab.tasks.manipulation.packing.rl_cfg import packing_state_ppo_cfg
from pal_mjlab.tasks.manipulation.packing.scene import (
  crate_height,
  crate_pose,
  packing_scene_cfg,
)
from pal_mjlab.tasks.manipulation.scenarios import LIBRARY
from pal_mjlab.tasks.manipulation.scenarios.places import _shared_out, facts, places
from pal_mjlab.tasks.manipulation.scenarios.scenario import FACTS, Scenario
from pal_mjlab.tasks.manipulation.scenarios.scene import (
  box_cfg,
  crate_cfg,
  put,
  put_box,
)
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from test_eurobox import unpainted

needs_controller = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)
PARKED = (-30.0, 10.0, 1.0)
RIM = 0.17


@dataclass(frozen=True)
class ShelfRanges:
  height: tuple[float, float] = (0.8, 0.9)


class Shelf(Scenario):
  """A board on the wall with a box, and a low crate beside it."""

  name, title = "shelf", "Shelf"
  offers = ("box_half", "box_mass", "crate", "crate_stands_at")
  crates = {"shelf_crate": RIM}
  furniture = {"shelf": "shelf"}
  ranges = ShelfRanges()

  def entities(self):
    def board() -> mujoco.MjSpec:
      spec = mujoco.MjSpec()
      body = spec.worldbody.add_body(name="shelf")
      size, kind = [0.2, 0.6, 0.01], mujoco.mjtGeom.mjGEOM_BOX
      body.add_geom(name="board", type=kind, size=size, pos=[0, 0, -0.01])
      return spec

    away = EntityCfg.InitialStateCfg(pos=(-30.0, 12.0, 0.5))
    crate = crate_cfg("eurobox_ribbed_170", PARKED)
    return {
      "shelf": EntityCfg(spec_fn=board, init_state=away),
      "shelf_crate": crate,
      "box": box_cfg(),
    }

  def draw_layout(self, env, number, ranges):
    low, high = ranges.height
    height = low + (high - low) * torch.rand(number, device=env.device)
    half = torch.tensor([[0.05, 0.025, 0.025]], device=env.device).repeat(number, 1)
    return {
      "height": height,
      "box_half": half,
      "box_mass": 0.2 * torch.ones_like(height),
    }

  def draw_poses(self, env, layout, ranges):
    height, one = layout["height"], torch.ones_like(layout["height"])
    upright = [one, 0 * one, 0 * one, 0 * one]
    lying = height + layout["box_half"][:, 2]
    return {
      "box": torch.stack([0.45 * one, 0.4 * one, lying, *upright], 1),
      "crate": torch.stack([0.5 * one, -0.2 * one, height, *upright], 1),
    }

  def put_up(self, env, env_ids, layout, poses):
    height = layout["height"]
    shelf = torch.zeros((len(height), 7), device=env.device)
    shelf[:, 0], shelf[:, 2], shelf[:, 3] = 0.5, height, 1
    put(env, env_ids, "shelf", shelf)
    put(env, env_ids, "shelf_crate", poses["crate"])
    put_box(env, env_ids, "box", layout["box_half"], layout["box_mass"], poses["box"])
    body = env.scene["shelf_crate"].indexing.body_ids[0]
    env.sim.model.body_gravcomp[env_ids, body] = 0.0

  def facts(self, layout):
    height = layout["height"]
    return {
      "box_half": layout["box_half"],
      "box_mass": layout["box_mass"],
      "crate": torch.zeros_like(height, dtype=torch.long),
      "crate_stands_at": height,
    }

  def movers(self, env, layout):
    ids = {"box": env.scene["box"].indexing, "crate": env.scene["shelf_crate"].indexing}
    return {
      name: (one.free_joint_q_adr[None], one.free_joint_v_adr[None])
      for name, one in ids.items()
    }


def _make_env(scenarios, robots: int, **shares: float) -> ManagerBasedRlEnv:
  cfg = packing_env_cfg(scenarios, robots)
  cfg.events["scenarios"].params["shares"] |= shares
  with unpainted():
    return ManagerBasedRlEnv(cfg, "cpu")


@pytest.fixture(scope="module")
def shelf():
  env = _make_env([Shelf()], 4)
  yield env
  env.close()


@pytest.fixture(scope="module")
def both():
  env = _make_env([Table(), Shelf()], 9, table=2.0)
  env.reset(seed=0)
  yield env
  env.close()


def _sizes(env) -> dict[str, dict[str, tuple]]:
  names, sizes = env.observation_manager.active_terms, env.observation_manager
  return {
    group: dict(zip(terms, sizes.group_obs_term_dim[group], strict=True))
    for group, terms in names.items()
  }


def _step(env, count: int = 1) -> dict[str, torch.Tensor]:
  for _ in range(count):
    seen, reward, *_ = env.step(torch.zeros((env.num_envs, 18)))
    assert reward.isfinite().all()
  return seen


@needs_controller
def test_a_scenario_from_outside_the_library_needs_nothing_else(shelf) -> None:
  shelf.reset(seed=0)
  _step(shelf, 20)
  height = places(shelf).layouts["shelf"]["height"]
  assert ((0.8 <= height) & (height <= 0.9)).all()
  assert (crate_height(shelf) == RIM).all()
  box, crate = shelf.scene["box"].data.root_link_pos_w, crate_pose(shelf)
  assert torch.allclose(box[:, 2], height + 0.025, atol=2e-3), (
    "the box lies on the board"
  )
  assert torch.allclose(crate[:, 2], height, atol=2e-3), "and so does the crate"


@needs_controller
def test_the_skill_is_the_same_in_every_scenario(shelf, both) -> None:
  assert _sizes(shelf) == _sizes(both)
  assert shelf.reward_manager.active_terms == both.reward_manager.active_terms
  assert shelf.termination_manager.active_terms == both.termination_manager.active_terms


@pytest.mark.parametrize("shares", [(1.0,), (1.0, 1.0), (3.0, 1.0), (0.5, 0.3, 0.2)])
def test_every_part_of_the_robots_has_the_shares(shares) -> None:
  which = _shared_out(shares, 400)
  wanted = torch.tensor(shares) / sum(shares)
  for part in (which, which[:100], which[-50:]):
    count = torch.bincount(part, minlength=len(shares))
    assert ((count - wanted * len(part)).abs() <= len(shares)).all()


def test_no_scenario_goes_without_robots() -> None:
  with pytest.raises(ValueError, match="too few"):
    _shared_out((1.0, 1.0, 1.0), 2)
  with pytest.raises(ValueError, match="share"):
    _shared_out((1.0, 0.0), 10)


@needs_controller
def test_each_robot_has_the_things_of_its_own_scenario(both) -> None:
  both.reset(seed=1)
  here, seen = places(both), _step(both, 5)
  assert torch.bincount(here.which).tolist() == [6, 3]
  shelf = here.which == 1
  assert ((facts(both)["crate"] == 4) == shelf).all(), "the shelf's crate is the fifth"

  def ahead(name: str) -> torch.Tensor:
    return (both.scene[name].data.root_link_pos_w - both.scene.env_origins)[:, 0]

  assert ((ahead("shelf_crate") > 0) == shelf).all()
  assert ((ahead("shelf") > 0) == shelf).all()
  assert ((ahead("table") > 0) == ~shelf).all()
  tables = torch.stack([ahead(f"crate_{h}") > 0 for h in (120, 170, 240, 320)], 1)
  assert (tables.sum(1) == (~shelf).long()).all()
  # The observations are those of the crate that each robot has before it.
  told = seen["state"][:, sum(s for (s,) in _state_sizes(both, "crate_size"))]
  assert torch.allclose(told, crate_height(both))
  assert told[shelf] == pytest.approx(RIM)


def _state_sizes(env, until: str) -> list[tuple[int]]:
  terms = _sizes(env)["state"]
  return [terms[name] for name in list(terms)[: list(terms).index(until)]]


@needs_controller
def test_resetting_some_leaves_the_others_alone(both) -> None:
  both.reset(seed=2)
  before = both.sim.data.qpos.clone()
  known = {name: value.clone() for name, value in facts(both).items()}
  chosen = torch.tensor([0, 1])  # one of each
  assert places(both).which[chosen].unique().numel() == 2
  both.reset(env_ids=chosen)
  others = torch.ones(both.num_envs, dtype=torch.bool)
  others[chosen] = False
  for name, value in known.items():
    assert torch.equal(facts(both)[name][others], value[others]), name
  assert torch.allclose(both.sim.data.qpos[others], before[others], atol=1e-6)


@needs_controller
def test_the_log_tells_the_scenarios_apart(both, monkeypatch) -> None:
  both.reset(seed=3)
  both.episode_length_buf[:] = both.max_episode_length - 1
  _step(both)
  log = both.extras["log"]
  for name in ("table", "shelf"):
    assert log[f"Starts/{name}_share_real"] == 1.0
    assert log[f"Stages/{name}_real_touched"] == 0.0
  assert not math.isnan(log["Starts/shelf_success_real"])


@needs_controller
def test_what_was_learned_at_the_table_goes_on_elsewhere(shelf, both, tmp_path) -> None:
  """From one scenario to another, and to all at once."""
  agent = packing_state_ppo_cfg()
  agent.num_steps_per_env, agent.save_interval = 4, 1

  def runner(env, folder: str):
    wrapped = RslRlVecEnvWrapper(env)
    return load_runner_cls(TASK)(wrapped, asdict(agent), str(tmp_path / folder), "cpu")

  first = runner(both, "library")
  first.learn(1)
  checkpoint = tmp_path / "library" / "model_1.pt"
  first.save(str(checkpoint))
  second = runner(shelf, "shelf")
  second.load(str(checkpoint))
  learned, here = (one.alg.actor.state_dict() for one in (first, second))
  assert all(torch.equal(value, here[name]) for name, value in learned.items())
  second.learn(1)


def test_two_scenarios_share_only_what_is_alike() -> None:
  shared = packing_scene_cfg(1, LIBRARY).entities
  assert list(shared).count("box") == 1

  class Other(Shelf):
    name = "other"

    def entities(self):
      return super().entities() | {"box": crate_cfg("eurobox_ribbed_170", PARKED)}

  with pytest.raises(ValueError, match="another entity called box"):
    packing_scene_cfg(1, [Table(), Other()])
  with pytest.raises(ValueError, match="same name"):
    packing_scene_cfg(1, [Table(), Table()])


def test_a_task_says_what_a_scenario_lacks() -> None:
  class Empty(Shelf):
    name = "empty"
    offers = ("crate", "crate_stands_at")

  with pytest.raises(ValueError, match="empty: it does not tell box_half, box_mass"):
    packing_env_cfg([Empty()])


def test_scenarios_tell_what_they_offer() -> None:
  for one in LIBRARY:
    assert set(one.offers) <= set(FACTS)


def test_the_layers_do_not_know_what_is_above_them() -> None:
  """A scenario knows no task, and the photoreal package neither."""
  folder = Path(manipulation.__file__).parent
  for file in (folder / "scenarios").rglob("*.py"):
    assert "manipulation.packing" not in file.read_text(), file
  above = ("manipulation.packing", "manipulation.scenarios")
  for file in (folder.parents[1] / "photoreal").glob("*.py"):
    if file.name != "bench.py":  # It times the packing task.
      assert not any(name in file.read_text() for name in above), file


def test_tasks_are_named_after_the_scenarios() -> None:
  names = {
    task_name(view, one.title) for view in ("State", "Camera") for one in LIBRARY
  }
  names |= {task_name("State", "Library"), task_name("Camera", "Library")}
  assert names == {name for name in list_tasks() if name.startswith("Mjlab-Packing-")}
  assert len({one.name for one in LIBRARY}) == len(LIBRARY)
