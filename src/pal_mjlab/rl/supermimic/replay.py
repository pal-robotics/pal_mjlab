"""SuperMimic's replay buffer: transitions for the world model as k-step windows inside
episodes (paper Eq. 1). A window of length k starting at (t, e) uses the states s_t .. s_{t+k}
of env e and is valid when no episode ends before its last transition, so windows never mix
episodes.
"""

from __future__ import annotations

import torch


class ReplayBuffer:
  """SuperMimic's FIFO replay buffer (Algorithm A.1): the newest ``capacity`` rows per env.

  A row is a state. A transition row also holds the executed (noisy) action, the
  command state c it was scored against (``CommandModel.state``: opaque tensors, stored as
  given), its failure label and whether a push event kicked the robot at its end, and
  leads to the next row. When an episode ends, its terminal state is written as an extra row
  without an action, so the next row starts the new episode. A k-step window is then k
  consecutive transition rows plus the row after them, and never spans two episodes.
  """

  def __init__(
    self,
    num_envs: int,
    capacity: int,
    state_dim: int,
    action_dim: int,
    context_dim: int,
    device: str | torch.device,
  ) -> None:
    c, e = capacity, num_envs
    self.capacity, self.num_envs, self.device = capacity, num_envs, device
    self.state = torch.zeros(c, e, state_dim, device=device)
    self.pose = torch.zeros(c, e, 3, device=device)
    self.action = torch.zeros(c, e, action_dim, device=device)
    self.context = torch.zeros(c, e, context_dim, device=device)
    self.command: dict[str, torch.Tensor] = {}  # c's columns, allocated by the first add
    self.memory: dict[str, torch.Tensor] = {}  # stateful reward terms' memory, likewise
    self.failure = torch.zeros(c, e, dtype=torch.bool, device=device)
    self.pushed = torch.zeros(c, e, dtype=torch.bool, device=device)
    self.has_action = torch.zeros(c, e, dtype=torch.bool, device=device)
    self.count = torch.zeros(e, dtype=torch.long, device=device)  # rows written
    self._envs = torch.arange(e, device=device)

  def _write(
    self,
    envs: torch.Tensor,
    columns: dict[str, dict[str, torch.Tensor]],
    **fields: torch.Tensor,
  ) -> None:
    """``columns``: values of the dict columns (``command``, ``memory``) by store."""
    slot = self.count[envs] % self.capacity
    for name, value in fields.items():
      getattr(self, name)[slot, envs] = value
    for store, values in columns.items():
      for name, value in values.items():
        getattr(self, store)[name][slot, envs] = value
    self.count[envs] += 1

  def _check_columns(self, store: str, values: dict[str, torch.Tensor]) -> None:
    """Allocate a dict column's tensors on the first add; later adds must match."""
    columns = getattr(self, store)
    if self.count.sum() == 0:
      columns.clear()
      columns.update({
        name: torch.zeros(self.capacity, *v.shape, dtype=v.dtype, device=self.device)
        for name, v in values.items()
      })
      return
    layout = {n: (tuple(v.shape[2:]), v.dtype) for n, v in columns.items()}
    given = {n: (tuple(v.shape[1:]), v.dtype) for n, v in values.items()}
    if given != layout:
      raise ValueError(f"The {store} layout changed: {given} instead of {layout}.")

  @torch.no_grad()
  def add(
    self,
    state: torch.Tensor,
    pose: torch.Tensor,
    action: torch.Tensor,
    context: torch.Tensor,
    command: dict[str, torch.Tensor],
    failure: torch.Tensor,
    done: torch.Tensor,
    next_state: torch.Tensor,
    next_pose: torch.Tensor,
    memory: dict[str, torch.Tensor] | None = None,
    pushed: torch.Tensor | None = None,
  ) -> None:
    """One env step of all envs; ``next_*`` is only stored where the episode ended (its
    row keeps the transition's command state and memory). ``memory``: the stateful
    reward terms' memory before the step (``imagination.reward_memory``); ``pushed``:
    the envs a push event kicked at the end of the step (none if None)."""
    memory = memory or {}
    if pushed is None:
      pushed = torch.zeros_like(done, dtype=torch.bool)
    self._check_columns("command", command)
    self._check_columns("memory", memory)
    columns = {"command": command, "memory": memory}
    self._write(
      self._envs, columns, state=state, pose=pose, action=action, context=context,
      failure=failure, pushed=pushed, has_action=torch.ones_like(done),
    )  # fmt: skip
    ids = done.nonzero().squeeze(-1)
    if len(ids):
      at = {s: {n: v[ids] for n, v in d.items()} for s, d in columns.items()}
      self._write(
        ids, at, state=next_state[ids],
        pose=next_pose[ids], context=context[ids],
        failure=torch.zeros_like(ids, dtype=torch.bool),
        pushed=torch.zeros_like(ids, dtype=torch.bool),
        has_action=torch.zeros_like(ids, dtype=torch.bool),
      )  # fmt: skip

  # Sampling -----------------------------------------------------------------------

  def _rows(self, envs: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(slot, env) index pairs of absolute row numbers ``rows`` (any shape) of ``envs``."""
    envs = envs.reshape(envs.shape + (1,) * (rows.dim() - envs.dim())).expand_as(rows)
    return rows % self.capacity, envs

  def _sample_rows(
    self,
    n: int,
    lo_offset: int,
    hi_offset: int,
    generator: torch.Generator | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """n uniform (env, row) with oldest + lo_offset <= row < count - hi_offset."""
    envs = torch.randint(
      0, self.num_envs, (n,), device=self.device, generator=generator
    )
    oldest = (self.count[envs] - self.capacity).clamp_min(0)
    lo, hi = oldest + lo_offset, self.count[envs] - hi_offset
    span = (hi - lo).clamp_min(0)
    u = torch.rand(n, device=self.device, generator=generator)
    rows = lo + (u * span).long()
    return envs[span > 0], rows[span > 0]

  def sample_windows(
    self, n: int, k: int, generator: torch.Generator | None = None
  ) -> dict[str, torch.Tensor]:
    """n random k-step windows inside episodes (Eq. 1), with no pushed transition (a
    kick cannot be predicted from the state and action); ``command``: c of each of the k
    transitions, (n, k, ...) per tensor."""
    envs, rows = [], []
    for _ in range(100):
      if sum(len(r) for r in rows) >= n:
        break
      e, r = self._sample_rows(2 * n, 0, k, generator)
      steps = r[:, None] + torch.arange(k, device=self.device)
      at = self._rows(e, steps)
      ok = (self.has_action[at] & ~self.pushed[at]).all(-1)
      envs.append(e[ok])
      rows.append(r[ok])
    e, r = torch.cat(envs)[:n], torch.cat(rows)[:n]
    if len(r) < n:
      raise RuntimeError(f"only {len(r)} of {n} valid {k}-step windows in the buffer")
    steps = r[:, None] + torch.arange(k + 1, device=self.device)
    idx = self._rows(e, steps)
    first = self._rows(e, r)
    return {
      "states": self.state[idx],
      "poses": self.pose[idx],
      "actions": self.action[idx][:, :k],
      "context": self.context[first],
      "command": {n: v[idx][:, :k] for n, v in self.command.items()},
      "failure": self.failure[idx][:, :k],
    }

  def sample_starts(
    self,
    n: int,
    history: int,
    generator: torch.Generator | None = None,
  ) -> dict[str, torch.Tensor]:
    """n imagination starts (transition rows) with their last ``history`` rows.

    History rows before the episode's first row repeat that first row, as the env
    backfills a reset env's observation history. ``last_action`` of a row is the action
    executed in the row before it (zero at an episode start), ``prev_action`` the one
    before that; ``history_command`` the rows' command states.
    """
    envs, rows = [], []
    for _ in range(100):
      if sum(len(r) for r in rows) >= n:
        break
      # Keep history + 1 rows behind the start in the buffer for the last actions.
      e, r = self._sample_rows(2 * n, history + 1, 0, generator)
      ok = self.has_action[self._rows(e, r)]
      envs.append(e[ok])
      rows.append(r[ok])
    e, r = torch.cat(envs)[:n], torch.cat(rows)[:n]
    if len(r) < n:
      raise RuntimeError(f"only {len(r)} of {n} valid starts in the buffer")
    back = torch.arange(history - 1, -1, -1, device=self.device)
    hist = r[:, None] - back  # (n, history) row numbers, oldest first
    # The start's episode begins after the latest terminal row before it (if any); older
    # history rows repeat the episode's first row.
    before = hist - 1
    terminal = ~self.has_action[self._rows(e, before)]
    first = torch.where(terminal, before, torch.full_like(before, -1)).amax(1) + 1
    hist = torch.maximum(hist, first[:, None])
    prev = self._rows(e, hist - 1)
    last_action = self.action[prev] * self.has_action[prev][..., None]
    # Two rows back (still in the buffer: starts keep history + 1 rows behind them);
    # zero unless both rows before are in the episode.
    prev2 = self._rows(e, hist - 2)
    in_episode = (hist - 2 >= first[:, None])[..., None]
    prev_action = self.action[prev2] * (self.has_action[prev2][..., None] & in_episode)
    idx = self._rows(e, hist)
    start = self._rows(e, r)
    return {
      "state": self.state[start],
      "pose": self.pose[start],
      "context": self.context[start],
      "command": {n: v[start] for n, v in self.command.items()},
      "memory": {n: v[start] for n, v in self.memory.items()},
      "history_state": self.state[idx],
      "history_pose": self.pose[idx],
      "history_last_action": last_action,
      "history_prev_action": prev_action,
      "history_command": {n: v[idx] for n, v in self.command.items()},
    }