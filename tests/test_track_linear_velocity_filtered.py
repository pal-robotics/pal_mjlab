"""Tests for the stride-averaged precise velocity tracking reward."""

import math
from unittest.mock import Mock

import pytest
import torch
from pal_mjlab.tasks.velocity.mdp import rewards as r


def _term_and_env(commands, step_dt=0.02):
  env = Mock(num_envs=len(commands), device="cpu", step_dt=step_dt)
  env.extras = {"log": {}}
  robot = Mock()
  robot.data.root_link_lin_vel_b = torch.zeros(len(commands), 3)
  env.scene = {"robot": robot}
  env.command_manager.get_command = Mock(
    return_value=torch.tensor(commands, dtype=torch.float32)
  )
  return r.track_linear_velocity_filtered(Mock(params={}), env), env, robot


def _call(term, env):
  return term(env, std=0.1, std_per_mps=0.1, command_name="twist", time_constant=0.5)


def test_low_speed_is_discriminated():
  # Standing still on 0.1 / -0.2 m/s commands; exact tracking of a zero command.
  term, env, _ = _term_and_env([[0.1, 0, 0], [-0.2, 0, 0], [0.0, 0, 0]])
  value = _call(term, env)
  torch.testing.assert_close(value, torch.tensor([math.exp(-1.0), math.exp(-4.0), 1.0]))


def test_averages_out_stride_oscillation():
  # Mean 0.5 m/s with +-0.2 m/s oscillation at the step frequency (~2 Hz).
  term, env, robot = _term_and_env([[0.5, 0, 0]])
  values = []
  for i in range(200):
    v = 0.5 + 0.2 * math.sin(2 * math.pi * 2.0 * i * env.step_dt)
    robot.data.root_link_lin_vel_b = torch.tensor([[v, 0.0, 0.05]])
    values.append(_call(term, env).item())
  instantaneous = math.exp(-(0.2**2) / 0.1**2)  # Peak error without averaging.
  assert min(values[100:]) > 0.85 > instantaneous


def test_reset_restarts_average():
  term, env, robot = _term_and_env([[1.0, 0, 0]])
  robot.data.root_link_lin_vel_b = torch.tensor([[1.0, 0.0, 0.0]])
  assert _call(term, env).item() == pytest.approx(1.0)
  robot.data.root_link_lin_vel_b = torch.zeros(1, 3)
  assert _call(term, env).item() > 0.8  # Average lags behind the stop.
  term.reset(torch.tensor([0]))
  assert _call(term, env).item() == pytest.approx(math.exp(-1.0 / 0.1**2))
