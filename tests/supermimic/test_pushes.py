"""Pushes (``ImaginationCfg.push_event``): the imagined kick matches the env's, the policy's
gradient flows through it, kicks come at the event's rate, and the world model never
sees a pushed transition."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from pal_mjlab.rl.supermimic.heads import AnalyticHeads
from pal_mjlab.rl.supermimic.replay import ReplayBuffer
from pal_mjlab.rl.supermimic.state import heading_pose, heading_state, push_state

B, NJ = 64, 5


def _random_qpos_qvel(g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
  quat = torch.randn(B, 4, generator=g)
  quat = quat / quat.norm(dim=-1, keepdim=True)
  qpos = torch.cat([torch.randn(B, 3, generator=g), quat, torch.randn(B, NJ, generator=g)], -1)
  qvel = torch.randn(B, 6 + NJ, generator=g)
  return qpos, qvel


def test_push_state_matches_mjlab_push():
  """mjlab adds the kick to the world-frame root velocity, then writes the free joint's
  qvel (linear in the world frame, angular in the body frame)."""
  g = torch.Generator().manual_seed(0)
  qpos, qvel = _random_qpos_qvel(g)
  kick = torch.randn(B, 6, generator=g)
  quat = qpos[:, 3:7]
  pushed = qvel.clone()
  pushed[:, :3] += kick[:, :3]
  ang_w = quat_apply(quat, qvel[:, 3:6]) + kick[:, 3:]
  pushed[:, 3:6] = quat_apply_inverse(quat, ang_w)
  got = push_state(heading_state(qpos, qvel), heading_pose(qpos), kick)
  torch.testing.assert_close(got, heading_state(qpos, pushed), atol=1e-5, rtol=1e-5)


def test_zero_kick_is_identity_and_gradient_passes():
  g = torch.Generator().manual_seed(1)
  qpos, qvel = _random_qpos_qvel(g)
  state = heading_state(qpos, qvel).requires_grad_(True)
  pose = heading_pose(qpos)
  torch.testing.assert_close(push_state(state, pose, torch.zeros(B, 6)), state)
  kick = torch.randn(B, 6, generator=g)
  (grad,) = torch.autograd.grad(push_state(state, pose, kick)[:, 7:].sum(), state)
  # Velocities and joints pass through unchanged (the kick depends on the tilt only).
  torch.testing.assert_close(grad[:, 7:], torch.ones(B, state.shape[1] - 7))


def _heads(rate: float) -> SimpleNamespace:
  low = torch.tensor([-0.5, -0.5, -0.4, -0.52, -0.52, -0.78])
  return SimpleNamespace(push_rate=rate, push_low=low, push_high=-low, device="cpu")


def test_kicks_come_at_the_event_rate_within_its_ranges():
  heads = _heads(0.02 / 2.0)  # dt 0.02 s, interval_range_s (1, 3)
  kick = AnalyticHeads.sample_push(heads, 200_000, torch.Generator().manual_seed(2))  # type: ignore[arg-type]
  pushed = kick.abs().sum(-1) > 0
  assert pushed.float().mean().item() == pytest.approx(0.01, rel=0.05)
  assert (kick[pushed].abs() <= heads.push_high).all()
  assert (kick[pushed].abs().amax(0) > 0.95 * heads.push_high).all()


def test_no_push_event_draws_nothing():
  g = torch.Generator().manual_seed(3)
  before = g.get_state()
  kick = AnalyticHeads.sample_push(_heads(0.0), 8, g)  # type: ignore[arg-type]
  assert torch.equal(kick, torch.zeros(8, 6))
  assert torch.equal(g.get_state(), before)


@pytest.mark.parametrize("seed", range(3))
def test_windows_skip_pushed_transitions(seed):
  """State = (env step t, env); some transitions pushed, some episodes ended."""
  e, steps = 6, 120
  g = torch.Generator().manual_seed(seed)
  buf = ReplayBuffer(e, 50, 2, 1, 1, "cpu")
  envs = torch.arange(e, dtype=torch.float)
  pushed_at = set()
  for t in range(steps):
    state = torch.stack([torch.full((e,), float(t)), envs], 1)
    done = torch.rand(e, generator=g) < 0.05
    pushed = torch.rand(e, generator=g) < 0.1
    pushed_at |= {(t, int(i)) for i in pushed.nonzero().squeeze(-1)}
    buf.add(
      state, torch.zeros(e, 3), torch.zeros(e, 1), torch.zeros(e, 1), {}, done, done,
      state + torch.tensor([1.0, 0.0]), torch.zeros(e, 3), pushed=pushed,
    )  # fmt: skip
  assert buf.pushed.any()
  w = buf.sample_windows(400, 4, g)
  s = w["states"]
  for row in s[:, :-1]:  # the transitions of each window
    for t, env in row.tolist():
      assert (int(t), int(env)) not in pushed_at
