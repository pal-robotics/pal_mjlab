"""The packing task at the table gives what it gave before it became one scenario of many.

python tests/test_packing_unchanged.py records it anew, for when a change is wanted.
"""

from pathlib import Path

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import TASK
from test_eurobox import unpainted

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

RECORD = Path(__file__).parent / "data" / "packing_at_the_table.pt"
SHOWN = (1, 10, 20)
"""The steps whose observations are compared. The rewards are compared at every one."""


def play() -> dict[str, torch.Tensor]:
  """Twenty random steps of four robots, one of which starts again on the way. On the CPU,
  where every run gives the same."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 4
  with unpainted():
    env = ManagerBasedRlEnv(cfg, "cpu")
  dice = torch.Generator().manual_seed(1)
  seen, _ = env.reset(seed=5)
  found, rewards = {f"{name}_0": seen[name].clone() for name in ("critic", "where")}, []
  env.episode_length_buf[1] = env.max_episode_length - 12
  for step in range(1, SHOWN[-1] + 1):
    seen, reward, *_ = env.step(2 * torch.rand((4, 18), generator=dice) - 1)
    rewards.append(torch.cat([reward[:, None], env.reward_manager._step_reward], 1))
    if step in SHOWN:
      found |= {f"{name}_{step}": seen[name].clone() for name in ("critic", "where")}
  env.close()
  return {**found, "rewards": torch.stack(rewards)}


def test_the_same_seed_gives_the_same_observations_and_rewards() -> None:
  recorded, found = torch.load(RECORD, weights_only=True), play()
  assert set(found) == set(recorded)
  for name, value in found.items():
    torch.testing.assert_close(value, recorded[name], atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
  torch.save(play(), RECORD)
