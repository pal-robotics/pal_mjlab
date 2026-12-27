"""Pictures that reach the policy some time after they were taken."""

import torch

_NOW = 1e-4
"""Seconds. Less is only what rounding leaves over."""


class LatePictures:
  """What each robot has of its camera while newer pictures are under way.

  The first picture of an episode is there at once: before a start, a robot has stood still
  and seen it already.

  Args:
    shape: of one picture.
    most: how many pictures of one robot can be under way at the same time.
  """

  def __init__(
    self, num_envs: int, shape: tuple[int, ...], most: int, device: str
  ) -> None:
    self.seen = torch.zeros((num_envs, *shape), dtype=torch.uint8, device=device)
    """The newest that has come in. The next one overwrites it."""
    self.new = torch.zeros(num_envs, dtype=torch.bool, device=device)
    """Whether it has come in at this very step."""
    self._under_way = torch.zeros(
      (most, num_envs, *shape), dtype=torch.uint8, device=device
    )
    self._left = torch.full((most, num_envs), torch.inf, device=device)
    """Seconds until each comes in."""
    self._number = torch.zeros(num_envs, dtype=torch.long, device=device)
    """How many were sent before in this episode."""
    self._sent = torch.zeros(num_envs, dtype=torch.bool, device=device)

  def forget(self, env_ids: torch.Tensor | slice) -> None:
    """A new episode: what is still under way does not count any more."""
    self._left[:, env_ids] = torch.inf
    self._number[env_ids] = 0
    self._sent[env_ids] = False
    self.new[env_ids] = False

  def send(
    self, pictures: torch.Tensor, env_ids: torch.Tensor, delay: torch.Tensor
  ) -> None:
    """The pictures that these robots take now, and the seconds until each comes in.

    Doing it once more before `wait` replaces them.
    """
    number = self._number[env_ids]
    slot = number % len(self._left)
    self._under_way[slot, env_ids] = pictures
    self._left[slot, env_ids] = torch.where(number == 0, 0.0, delay)
    self._sent[env_ids] = True

  def receive(self) -> None:
    """Bring `seen` and `new` up to date."""
    slot, env_ids = (self._left < _NOW).nonzero().unbind(1)
    self.seen[env_ids] = self._under_way[slot, env_ids]
    self.new[env_ids] = True

  def wait(self, dt: float) -> None:
    """Let time pass."""
    self._left[(self._left < _NOW) & self.new] = torch.inf
    self._left -= dt
    self._number += self._sent
    self._sent[:] = False
    self.new[:] = False
