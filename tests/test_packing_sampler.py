"""Which start an episode gets."""

import pytest
import torch
from pal_mjlab.tasks.manipulation.packing.starts import (
  KINDS,
  RecentSuccess,
  shares_of_kinds,
)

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
  assert shares.tolist() == [1.0] + [0.0] * 6


def test_prefers_two_in_three() -> None:
  success = _success(0.0, real=0.0, in_hand=0.3, over_crate=2 / 3, inside=1.0)
  shares = dict(zip(KINDS, shares_of_kinds(success, ALL).tolist(), strict=True))
  assert shares["over_crate"] == max(shares.values())
  assert shares["over_crate"] > 5 * shares["in_hand"] > 0
  assert shares["over_crate"] > 5 * shares["inside"] > 0


def test_works_before_there_are_own_moments() -> None:
  stored = torch.tensor([not kind.startswith("own") for kind in KINDS])
  shares = shares_of_kinds(_success(0.5), stored)
  assert shares[~stored].tolist() == [0.0] * 3
  assert (shares[stored] > 0.1).all()
  assert shares.sum().item() == pytest.approx(1.0)
  only_real = torch.arange(len(KINDS)) == 0
  assert shares_of_kinds(_success(0.0), only_real).tolist() == [1.0] + [0.0] * 6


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
