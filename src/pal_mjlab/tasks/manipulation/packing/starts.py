"""Where episodes start: at stored states, mostly at those the policy learns most from."""

from __future__ import annotations

import torch

KINDS = (
  "real",
  "in_hand",
  "over_crate",
  "inside",
  "own_loose",
  "own_held",
  "own_over",
)
"""The real start, those of the library of grasps, and moments of the policy's own."""


def shares_of_kinds(success: torch.Tensor, stored: torch.Tensor) -> torch.Tensor:
  """How often each kind is used, given its success, and whether there are any of it.

  Real starts get as much as they succeed and at least a fifth. The rest goes mostly to
  kinds that succeed about two times in three, where there is the most to learn.
  """
  weight = torch.exp(-(((success - 2 / 3) / 0.2) ** 2)) + 0.05
  weight = weight * stored
  weight[0] = 0.0
  rest = weight.sum()
  real = torch.where(rest > 0, success[0].clamp(min=0.2), 1.0)
  shares = weight / rest.clamp(min=1e-9) * (1 - real)
  shares[0] = real
  return shares


class RecentSuccess:
  """The share of each kind's last episodes that succeeded, and 0.5 before the first."""

  def __init__(self, episodes: int, device: str) -> None:
    self._last = torch.zeros((len(KINDS), episodes), device=device)
    self._count = [0] * len(KINDS)

  def add(self, kind: torch.Tensor, success: torch.Tensor) -> None:
    """Take note of episodes that ended. Those of kind -1 do not count."""
    episodes = self._last.shape[1]
    for number, count in enumerate(self._count):
      new = success[kind == number][-episodes:].float()
      places = torch.arange(count, count + len(new), device=new.device) % episodes
      self._last[number, places] = new
      self._count[number] += len(new)

  def mean(self) -> torch.Tensor:
    known = torch.tensor(self._count, device=self._last.device)
    known = known.clamp(max=self._last.shape[1])
    return torch.where(known > 0, self._last.sum(1) / known.clamp(min=1), 0.5)
