"""Plays recorded motions through the action of a policy, to see the robot move."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from pal_mjlab.tasks.manipulation.mdp.actions import UpperBodyAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_APPROACH = 0.5
"""Of the greatest speed of the action, on the way to the first frame of a clip."""


class MotionPlayer:
  """A policy that plays the clips of a library one after the other, without end.

  The library is a folder packed for supermimic. No clip starts from a stand, so the
  robot is brought to its first frame before. Environment n starts with clip n, and
  starts over with it after a reset.
  """

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    library: str | Path,
    clips: tuple[str, ...] = (),
    height: float | None = None,
    action: str = "upper_body",
  ) -> None:
    """`clips` are the names of those to play, in this order. Without, it plays all.

    With `height`, in metres, the base stays there and not at the clips' own height.
    """
    term = env.action_manager.get_term(action)
    assert isinstance(term, UpperBodyAction)
    self._env, self._term = env, term
    dims = env.action_manager.action_term_dim
    before = sum(dims[: env.action_manager.active_terms.index(action)])
    self._columns = slice(before, before + term.action_dim)

    library = Path(library)
    names = json.loads((library / "motion_names.json").read_text())
    if missing := set(clips) - set(names):
      raise ValueError(f"{library} has no {missing}, only {', '.join(names)}")
    joints = json.loads((library / "joint_names.json").read_text())
    order = [joints.index(name) for name in term.joint_names]
    joint_pos = np.load(library / "joint_pos.npy")[:, order]
    base = np.load(library / "root_pos_w.npy")[:, 2:]
    if height is not None:
      base = np.full_like(base, height)
    frames = np.concatenate([joint_pos, base], 1)
    ends = np.load(library / "motion_ends.npy")
    starts = np.concatenate([[0], ends[:-1]])
    chosen = [names.index(name) for name in clips or names]

    def on_device(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
      return torch.as_tensor(array, dtype=dtype, device=env.device)

    self._names = [names[clip] for clip in chosen]
    self._frames = on_device(frames, torch.float32)
    self._starts = on_device(starts[chosen], torch.long)
    self._ends = on_device(ends[chosen], torch.long)
    self._first = torch.arange(env.num_envs, device=env.device) % len(chosen)
    self._clip = self._first
    self._frame = self._starts[self._clip]
    self._arrived = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  @property
  def playing(self) -> list[str]:
    """The clip that each environment plays."""
    return [self._names[clip] for clip in self._clip.tolist()]

  def __call__(self, obs) -> torch.Tensor:
    del obs
    env, term = self._env, self._term
    self._begin(env.episode_length_buf == 0, self._first)
    done = self._frame == self._ends[self._clip]
    self._begin(done, (self._clip + 1) % len(self._names))

    step = (self._frames[self._frame] - term.target) / term.max_step
    farthest = step.abs().amax(1, keepdim=True)
    self._arrived |= farthest[:, 0] <= _APPROACH
    slower = (_APPROACH / farthest.clamp(min=_APPROACH)).masked_fill(
      self._arrived[:, None], 1.0
    )
    self._frame = self._frame + self._arrived
    action = torch.zeros(
      (env.num_envs, env.action_manager.total_action_dim), device=env.device
    )
    action[:, self._columns] = step * slower
    return action

  def _begin(self, envs: torch.Tensor, clip: torch.Tensor) -> None:
    self._clip = torch.where(envs, clip, self._clip)
    self._frame = torch.where(envs, self._starts[self._clip], self._frame)
    self._arrived &= ~envs
