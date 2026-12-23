"""The distribution of commands from -1 to 1, against numbers worked out in other ways."""

import math

import numpy as np
import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from pal_mjlab.tasks.manipulation.rl.bounded_commands import BoundedCommands
from rsl_rl.modules import MLP

DIMS = 3


def _of(raw_mode, raw_focus, init_std: float = 0.2) -> BoundedCommands:
  commands = BoundedCommands(DIMS, init_std=init_std)
  rows = [torch.full((1, DIMS), float(raw)) for raw in (raw_mode, raw_focus)]
  commands.update(torch.stack(rows, -2))
  return commands


@pytest.mark.parametrize("std", [0.05, 0.1, 0.2, 0.3, 0.5])
def test_it_starts_with_the_noise_that_is_asked_for(std) -> None:
  commands = _of(0, 0, std)
  assert commands.std == pytest.approx(torch.full((1, DIMS), std), rel=1e-4)
  assert commands.mean == pytest.approx(torch.zeros(1, DIMS), abs=1e-6)


def test_impossible_noise_is_refused() -> None:
  with pytest.raises(ValueError, match="0.58"):
    BoundedCommands(DIMS, init_std=0.6)


def test_it_gets_fine_quickly() -> None:
  """rsl_rl's Beta needs a raw output of 50 for a deviation of 0.1."""
  assert _of(0, 1.5).std.max() < 0.1
  assert _of(0, 3).std.max() < 0.05
  assert _of(0, -3).std.min() > 0.49


@pytest.mark.parametrize("focus", [-30.0, 0.0, 30.0])
@pytest.mark.parametrize("mode", [-30.0, 0.0, 30.0])
def test_nothing_breaks_far_out(mode, focus) -> None:
  commands = _of(mode, focus)
  actions = commands.sample()
  assert actions.abs().max() <= 1 and commands.std.min() > 0.0
  for value in (commands.log_prob(actions), commands.entropy, commands.std):
    assert value.isfinite().all()
  raw = torch.full((1, 2, DIMS), 1.0, requires_grad=True)
  far = raw * torch.tensor([mode, focus])[:, None]
  commands.update(far)
  (commands.log_prob(actions) + commands.entropy).sum().backward()
  assert raw.grad.isfinite().all()


@pytest.mark.parametrize(("mode", "focus"), [(0.0, 0.0), (1.5, 1.0), (-3.0, 2.0)])
def test_probabilities_and_entropy_are_right(mode, focus) -> None:
  commands = _of(mode, focus)
  edges = torch.linspace(-1, 1, 200_001, dtype=torch.float64)
  middles = ((edges[1:] + edges[:-1]) / 2).float()
  each = commands.log_prob(middles[:, None].expand(-1, DIMS)).double() / DIMS
  density, width = each.exp(), 2 / 200_000
  assert (density.sum() * width).item() == pytest.approx(1, abs=1e-3)
  entropy = -(density * each).sum() * width * DIMS
  # rsl_rl gives the entropy before the stretching from 0..1 to -1..1.
  assert commands.entropy.item() + DIMS * math.log(2) == pytest.approx(
    entropy.item(), abs=1e-2
  )
  mean = (density * middles).sum() * width
  assert commands.mean[0, 0].item() == pytest.approx(mean.item(), abs=1e-3)


def test_distance_between_two_is_right() -> None:
  old, new = _of(0.5, 2.0), _of(0.7, 2.3)
  torch.manual_seed(0)
  old.update(
    torch.stack(
      [torch.full((400_000, DIMS), 0.5), torch.full((400_000, DIMS), 2.0)], -2
    )
  )
  actions = old.sample()
  sampled = (old.log_prob(actions) - new.log_prob(actions)).mean().item()
  distance = _of(0, 0).kl_divergence(old.params, new.params)
  assert distance[0].item() == pytest.approx(sampled, rel=0.03)


def test_small_distances_survive_when_it_is_fine() -> None:
  """The learning rate follows distances of 0.01, also with a deviation of 0.03."""
  one, same = _of(0.3, 30.0), _of(0.3, 30.0)
  assert one.kl_divergence(one.params, same.params).abs().max() < 1e-6


def test_the_first_policy_is_the_same_everywhere_in_its_noise() -> None:
  commands = BoundedCommands(DIMS, init_std=0.2)
  mlp = MLP(5, commands.input_dim, (16,), "elu")
  commands.init_mlp_weights(mlp)
  commands.update(mlp(torch.randn(100, 5)))
  middle = commands.mean.abs() < 0.2
  assert (commands.std[middle] - 0.2).abs().max() < 0.02


def test_the_exported_command_is_the_mean(tmp_path) -> None:
  commands = _of(0.4, 1.0)
  raw = torch.randn(7, 2, DIMS)
  wanted = commands.deterministic_output(raw)
  commands.update(raw)
  assert torch.allclose(commands.mean, wanted)
  path = tmp_path / "commands.onnx"
  module = commands.as_deterministic_output_module()
  torch.onnx.export(module, (raw,), str(path), input_names=["raw"], external_data=False)
  [said] = ReferenceEvaluator(onnx.load(path)).run(None, {"raw": raw.numpy()})
  assert np.abs(said - wanted.numpy()).max() < 1e-5
