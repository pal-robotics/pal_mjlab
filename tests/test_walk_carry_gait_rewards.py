"""Tests for the walk-carry gait rewards (cadence, stomping, yaw tracking)."""

import math
from unittest.mock import Mock

import pytest
import torch
from pal_mjlab.tasks.velocity.mdp import rewards as r

DT = 0.02


def _env(commands, base_vel=None):
  n = len(commands)
  env = Mock(num_envs=n, device="cpu", step_dt=DT)
  env.extras = {"log": {}}
  robot = Mock()
  robot.data.root_link_lin_vel_b = (
    torch.zeros(n, 3) if base_vel is None else torch.tensor(base_vel)
  )
  robot.data.root_link_ang_vel_b = torch.zeros(n, 3)
  env.scene = {"robot": robot}
  env.command_manager.get_command = Mock(
    return_value=torch.tensor(commands, dtype=torch.float32)
  )
  return env, robot


def _contact(env, first_contact, last_air):
  sensor = Mock()
  sensor.compute_first_contact = Mock(return_value=torch.tensor(first_contact))
  sensor.data.last_air_time = torch.tensor(last_air)
  env.scene["feet"] = sensor
  return sensor


def _air(env):
  return r.feet_air_time_landing(
    env,
    sensor_name="feet",
    command_name="twist",
    target_air_time=0.35,
    max_air_time=0.5,
  )


def test_air_time_landing_penalizes_short_steps_and_caps_long_ones():
  # Slow walk (0.3 m/s, gate inactive), moving at the command.
  env, _ = _env([[0.3, 0, 0]] * 3, base_vel=[[0.3, 0, 0]] * 3)
  _contact(
    env,
    first_contact=[[True, False], [True, False], [True, True]],
    last_air=[[0.05, 0.0], [0.45, 0.0], [0.9, 0.4]],
  )
  value = _air(env) * DT  # Per landing.
  torch.testing.assert_close(value, torch.tensor([-0.30, 0.10, 0.15 + 0.05]))


def test_air_time_landing_ignores_reset_and_standing():
  env, _ = _env([[0.5, 0, 0], [0.0, 0, 0]])
  # Env 0: "landing" right after a reset (no recorded swing). Env 1: standing
  # command, a short recovery step is free.
  _contact(
    env, first_contact=[[True, True], [True, False]], last_air=[[0, 0], [0.1, 0]]
  )
  torch.testing.assert_close(_air(env), torch.zeros(2))


def test_air_time_landing_gates_only_the_reward():
  # 1 m/s command (gate fully active) while standing still: long steps in place pay
  # nothing, short steps are still penalized.
  env, _ = _env([[1.0, 0, 0]] * 2)
  _contact(env, first_contact=[[True, False]] * 2, last_air=[[0.45, 0], [0.15, 0]])
  value = _air(env) * DT
  torch.testing.assert_close(value, torch.tensor([0.0, -0.20]))


def test_touchdown_velocity_uses_speed_before_impact():
  env, robot = _env([[0.5, 0, 0]])
  robot.find_sites = Mock(return_value=([0, 1], ["left_foot", "right_foot"]))
  cfg = Mock(params={"asset_cfg": Mock(name="robot", site_names=("l", "r"))})
  cfg.params["asset_cfg"].name = "robot"
  sensor = _contact(env, first_contact=[[False, False]], last_air=[[0, 0]])
  term = r.feet_touchdown_velocity(cfg, env)

  def step(vz, first):
    robot.data.site_lin_vel_w = torch.tensor([[[0, 0, vz[0]], [0, 0, vz[1]]]])
    sensor.compute_first_contact = Mock(return_value=torch.tensor([first]))
    return term(env, sensor_name="feet", asset_cfg=cfg.params["asset_cfg"]) * DT

  # Swing: left foot falls at 1.0 m/s, right foot rises (not counted).
  assert step([-1.0, 0.5], [False, False]).item() == 0.0
  # Landing step: the foot already stopped, the cost uses the speed before it.
  assert step([0.0, 0.5], [True, True]).item() == pytest.approx(1.0)
  # Very hard landings are capped.
  step([-5.0, 0.0], [False, False])
  assert step([0.0, 0.0], [True, False]).item() == pytest.approx(4.0)
  term.reset(torch.tensor([0]))
  assert step([0.0, 0.0], [True, True]).item() == 0.0


def test_yaw_precise_tracking_rejects_not_turning():
  env, robot = _env([[0, 0, 0.5], [0, 0, 1.0], [0, 0, 0.0]])
  term = r.track_angular_velocity_filtered(Mock(params={}), env)
  call = lambda: term(env, std=0.15, std_per_radps=0.1, command_name="twist")  # noqa: E731
  value = call()
  # Not turning: ~0 on 0.5 rad/s (wide term: 0.61); exact on a zero command.
  assert value[0].item() < 1e-4
  assert value[2].item() == pytest.approx(1.0)
  robot.data.root_link_ang_vel_b = torch.tensor([[0, 0, 0.5], [0, 0, 0.9], [0, 0, 0]])
  term.reset(torch.tensor([0, 1, 2]))
  value = call()
  torch.testing.assert_close(
    value, torch.tensor([1.0, math.exp(-(0.1**2) / 0.15**2), 1.0])
  )


def test_yaw_precise_tracking_averages_stride_oscillation():
  env, robot = _env([[0, 0, 0.5]])
  term = r.track_angular_velocity_filtered(Mock(params={}), env)
  values = []
  for i in range(200):
    wz = 0.5 + 0.3 * math.sin(2 * math.pi * 1.5 * i * DT)
    robot.data.root_link_ang_vel_b = torch.tensor([[0.0, 0.0, wz]])
    values.append(term(env, std=0.15, std_per_radps=0.1, command_name="twist").item())
  assert min(values[100:]) > 0.6 > math.exp(-(0.3**2) / 0.15**2)


def test_angular_momentum_xy_ignores_yaw():
  env, _ = _env([[0, 0, 0]] * 2)
  env.scene["angmom"] = Mock(data=torch.tensor([[0.0, 0.0, 5.0], [1.0, 2.0, 5.0]]))
  value = r.angular_momentum_xy_penalty(env, sensor_name="angmom")
  torch.testing.assert_close(value, torch.tensor([0.0, 5.0]))
