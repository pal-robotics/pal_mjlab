"""How a packing policy is judged."""

from pathlib import Path

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import TASK
from pal_mjlab.tasks.manipulation.packing.evaluate import (
  ENDINGS,
  Episodes,
  EvaluateCfg,
  interval,
  judged_env_cfg,
  run_episodes,
  table_of,
)
from pal_mjlab.tasks.manipulation.packing.starts import KINDS
from test_eurobox import unpainted


@pytest.fixture(scope="module")
def env():
  if not STORED_CONTROLLERS.is_dir():
    pytest.skip("needs pal_kangaroo_policies")
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 16
  with unpainted():
    env = ManagerBasedRlEnv(cfg, get_test_device())
  yield env
  env.close()


def test_it_is_judged_from_real_starts_only(env, monkeypatch) -> None:
  monkeypatch.setattr(env.cfg, "episode_length_s", 1.0)
  zeros = torch.zeros((env.num_envs, 18), device=env.device)
  episodes = run_episodes(env, lambda _: zeros, 20, seed=3)

  assert len(episodes) == 20
  sampler = env.event_manager.get_term_cfg("starts").func
  assert (sampler.kind == KINDS.index("real")).all()
  assert not episodes.success.any()
  assert {ENDINGS[number] for number in episodes.ending.tolist()} == {"never touched"}
  assert (episodes.crate.bincount(minlength=4) > 0).sum() >= 2


def test_it_is_judged_with_the_noise_of_the_training() -> None:
  cfg = judged_env_cfg(EvaluateCfg(Path("model.pt"), episodes=20))
  assert cfg.observations["own"].enable_corruption
  assert cfg.events["starts"].params["library"] == ""
  assert cfg.scene.num_envs == 20
  cfg = judged_env_cfg(EvaluateCfg(Path("model.pt"), noise=False))
  assert not cfg.observations["own"].enable_corruption


def test_interval_of_a_share() -> None:
  low, high = interval(900, 1000)
  assert low == pytest.approx(0.8799, abs=1e-3) and high == pytest.approx(
    0.9171, abs=1e-3
  )
  assert interval(0, 10)[0] == 0 and interval(10, 10)[1] == 1


def test_the_table_counts_every_episode_once_in_each_part() -> None:
  number = 40
  generator = torch.Generator().manual_seed(0)
  episodes = Episodes(
    success=torch.rand(number, generator=generator) < 0.5,
    ending=torch.zeros(number, dtype=torch.long),
    crate=torch.randint(4, (number,), generator=generator),
    box_long=0.08 + 0.07 * torch.rand(number, generator=generator),
    distance=0.4 + 0.5 * torch.rand(number, generator=generator),
    aside=torch.rand(number, generator=generator) - 0.5,
    seconds=torch.full((number,), 10.0),
  )
  parts = table_of(episodes)
  assert set(parts) == {"crate", "box", "distance", "side"}
  for part, rows in parts.items():
    assert sum(count for _, _, count in rows) == number, part
    assert sum(good for _, good, _ in rows) == episodes.success.sum(), part
