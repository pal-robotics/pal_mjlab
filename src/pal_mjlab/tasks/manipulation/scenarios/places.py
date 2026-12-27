"""Which robot is in which scenario, and what is there now."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import torch

from pal_mjlab.tasks.manipulation.scenarios.scenario import Scenario, Values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_KEY = "places"


class Places:
  """The scenarios of an environment. Each robot stays in its own for good."""

  def __init__(
    self, env: ManagerBasedRlEnv, shares: Sequence[tuple[Scenario, float]]
  ) -> None:
    self._env = env
    self.scenarios = tuple(scenario for scenario, _ in shares)
    self._numbers = {one.name: number for number, one in enumerate(self.scenarios)}
    self.which = _shared_out([share for _, share in shares], env.num_envs).to(
      env.device
    )
    """(n,) the number of each robot's scenario."""
    self._robots = [
      (self.which == number).nonzero()[:, 0] for number in range(len(shares))
    ]
    crates: dict[str, float] = {}
    self._first_crate: list[int] = []
    for scenario in self.scenarios:
      self._first_crate.append(len(crates))
      crates |= scenario.crates
    self.crates = tuple(crates)
    """The entities of all scenarios that are crates. The fact "crate" is one of their
    numbers."""
    self.crate_heights = torch.tensor(list(crates.values()), device=env.device)
    self.layouts: dict[str, Values] = {}
    """By the names of the scenarios, a row for every robot, also for those elsewhere."""
    self.facts: Values = {}
    """By their names in `FACTS`. Of what a robot's scenario does not offer, zeros."""

  def in_scenario(
    self, scenario: Scenario, env_ids: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Which of these robots, or of all, are in this scenario."""
    number = self._numbers[scenario.name]
    if env_ids is None:
      return self._robots[number]
    return (
      env_ids if len(self.scenarios) == 1 else env_ids[self.which[env_ids] == number]
    )

  def scenario_of(self, env_ids: torch.Tensor) -> Scenario:
    """The one that all of these robots are in."""
    found = self.which[env_ids].unique().tolist() if len(self.scenarios) > 1 else [0]
    if len(found) > 1:
      raise ValueError("these robots are in different scenarios")
    return self.scenarios[found[0] if found else 0]

  def layout_of(self, env_ids: torch.Tensor) -> Values:
    layout = self.layouts[self.scenario_of(env_ids).name]
    return {name: value[env_ids] for name, value in layout.items()}

  def start_with(self, scenario: Scenario, layout: Values) -> None:
    """Make room for a scenario's values. `layout` has a row for every robot."""
    self.layouts[scenario.name] = layout
    here = self.in_scenario(scenario)
    for name, value in self._facts_of(scenario, layout).items():
      kept = self.facts.setdefault(name, torch.zeros_like(value))
      kept[here] = value[here]

  def remember(self, env_ids: torch.Tensor, scenario: Scenario, layout: Values) -> None:
    """These robots, all of this scenario, have new scenes."""
    kept = self.layouts[scenario.name]
    for name, value in layout.items():
      kept[name][env_ids] = value
    for name, value in self._facts_of(scenario, layout).items():
      self.facts[name][env_ids] = value

  def _facts_of(self, scenario: Scenario, layout: Values) -> Values:
    facts = scenario.facts(layout)
    if "crate" in facts:
      first = self._first_crate[self._numbers[scenario.name]]
      facts["crate"] = facts["crate"] + first
    return facts

  def register(self) -> None:
    self._env.extras[_KEY] = self


def places(env: ManagerBasedRlEnv) -> Places:
  if _KEY not in env.extras:
    raise RuntimeError("the environment needs the startup event `share_out`")
  return env.extras[_KEY]


def facts(env: ManagerBasedRlEnv) -> Values:
  return places(env).facts


def log_name(env: ManagerBasedRlEnv, scenario: Scenario) -> str:
  """What the names of a scenario's values in the log begin with, if there are several."""
  return "" if len(places(env).scenarios) == 1 else f"{scenario.name}_"


def split(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor
) -> Iterator[tuple[Scenario, torch.Tensor]]:
  """These robots, scenario by scenario, without the scenarios that none is in."""
  here = places(env)
  for scenario in here.scenarios:
    chosen = here.in_scenario(scenario, env_ids)
    if len(chosen) > 0:
      yield scenario, chosen


def _shared_out(shares: Sequence[float], number: int) -> torch.Tensor:
  """(number,) as many of each kind as its share says, mixed evenly, so that any part of the
  robots, such as the first hundred, has about the same shares."""
  if min(shares) <= 0:
    raise ValueError(f"every scenario needs a share of the robots, not {list(shares)}")
  if number < len(shares):
    raise ValueError(f"{number} robots are too few for {len(shares)} scenarios")
  wanted = torch.tensor(shares, dtype=torch.float64) / sum(shares)
  given, kinds = torch.zeros(len(shares), dtype=torch.float64), []
  for robot in range(1, number + 1):
    kind = int((wanted * robot - given).argmax())
    given[kind] += 1
    kinds.append(kind)
  return torch.tensor(kinds)
