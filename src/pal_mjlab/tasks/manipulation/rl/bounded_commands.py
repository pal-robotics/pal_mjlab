"""A policy's commands from -1 to 1, with noise that can become fine quickly."""

import math

import torch
from rsl_rl.modules.distribution import BetaDistribution
from torch import nn
from torch.distributions import Beta, kl_divergence

_FINEST = 0.03
"""The smallest standard deviation."""


class BoundedCommands(BetaDistribution):
  """rsl_rl's Beta distribution, by where its peak is and how narrow it is.

  For every command the network gives two numbers: the peak, squeezed into -1 to 1, and the
  focus. One more of it makes the focus e times as large, and the noise about 0.6 times. In
  rsl_rl's own parameters a deviation of 0.1 takes outputs of about 50, which a network
  does not reach in a training.

  It is the peak and not the mean that the network gives, because a wide distribution whose
  mean is near a limit would have its peak, without bounds, at the limit itself.

  Args:
    init_std: the standard deviation in the beginning, of commands around 0.
  """

  def __init__(self, output_dim: int, init_std: float = 0.2) -> None:
    super().__init__(output_dim)
    if not _FINEST < init_std < 1 / math.sqrt(3):
      raise ValueError(f"the noise can start from {_FINEST} to 0.58, not at {init_std}")
    self._start = math.log(_focus(init_std))

  def update(self, mlp_output: torch.Tensor) -> None:
    self._alpha, self._beta = _alpha_beta(mlp_output, self._start)
    self._distribution = Beta(self._alpha, self._beta)

  def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
    return _mean(mlp_output, self._start)

  def as_deterministic_output_module(self) -> nn.Module:
    return _Mean(self._start)

  def kl_divergence(
    self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
  ) -> torch.Tensor:
    # Differences of large numbers, too large for 32 bits when the noise is fine.
    old, new = (
      Beta(*(value.double() for value in params)) for params in (old_params, new_params)
    )
    return kl_divergence(old, new).sum(-1).float()

  def init_mlp_weights(self, mlp: nn.Module) -> None:
    """Start with `init_std` whatever is observed."""
    nn.init.zeros_(mlp[-2].weight[self.output_dim :])
    nn.init.zeros_(mlp[-2].bias[self.output_dim :])


class _Mean(nn.Module):
  """For the exported policy."""

  def __init__(self, start: float) -> None:
    super().__init__()
    self.start = start

  def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
    return _mean(mlp_output, self.start)


def _focus(std: float) -> float:
  """alpha + beta - 2 of a Beta distribution around 0 from -1 to 1 with this deviation."""
  return 1 / std**2 - 3


def _alpha_beta(
  mlp_output: torch.Tensor, start: float
) -> tuple[torch.Tensor, torch.Tensor]:
  peak, focus = mlp_output.unbind(-2)
  focus = (focus + start).clamp(max=math.log(_focus(_FINEST))).exp()
  peak = peak.sigmoid()
  return 1 + peak * focus, 1 + (1 - peak) * focus


def _mean(mlp_output: torch.Tensor, start: float) -> torch.Tensor:
  alpha, beta = _alpha_beta(mlp_output, start)
  return 2 * alpha / (alpha + beta) - 1
