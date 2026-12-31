"""Payload task variant with a commanded base height (squat) while standing."""

import pal_mjlab.tasks  # noqa: F401  # Populates the task registry.
import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

BASE_TASK = "Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated"
TASK = "Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Height-Actuated"
ROUGH_TASK = "Mjlab-Velocity-Rough-Pal-Kangaroo-Leg-Pelvis-Payload-Height-Actuated"
MAX_SQUAT = 0.30


@pytest.fixture
def env():
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 64
  # No resampling mid-test, so that the tests control who stands.
  cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
  cfg.commands["base_height"].resampling_time_range = (1e6, 1e6)
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  env.reset()
  yield env
  env.close()


def _set_standing(env, standing: torch.Tensor) -> None:
  env.command_manager.get_term("twist").is_standing_env[:] = standing


def _reward(env, name: str) -> torch.Tensor:
  term = env.reward_manager.get_term_cfg(name)
  return term.func(env, **term.params)


def _set_leg_lengths(env, offset: float) -> None:
  """Default pose with both leg lengths changed by ``offset`` (kinematics only)."""
  robot = env.scene["robot"]
  q = robot.data.default_joint_pos.clone()
  ids, _ = robot.find_joints(("leg_.*_length_joint",))
  q[:, ids] += offset
  robot.write_joint_state_to_sim(q, torch.zeros_like(q))
  root = robot.data.default_root_state.clone()
  root[:, :3] += env.scene.env_origins
  robot.write_root_state_to_sim(root)
  env.sim.forward()


def test_height_command_squats_only_while_standing(env):
  """Standing envs ramp to a random squat; walking envs return to nominal."""
  term = env.command_manager.get_term("base_height")
  standing = torch.arange(env.num_envs, device=env.device) % 2 == 0
  _set_standing(env, standing)
  assert (term.command == 0.0).all()  # Episodes start at the nominal height.

  max_step = term.cfg.max_speed * env.step_dt
  previous = term.command.clone()
  for _ in range(int(MAX_SQUAT / max_step) + 2):
    term.compute(env.step_dt)
    assert ((term.command - previous).abs() <= max_step + 1e-6).all()
    previous = term.command.clone()
  offset = term.command[:, 0]
  assert (offset[~standing] == 0.0).all()
  assert (offset >= -MAX_SQUAT).all() and (offset <= 0.0).all()
  assert offset[standing].min() < -0.15  # Deep squats are sampled...
  assert (offset[standing] == 0.0).any()  # ...and so is plain standing.

  _set_standing(env, torch.zeros_like(standing))
  for _ in range(int(MAX_SQUAT / max_step) + 2):
    term.compute(env.step_dt)
  assert (term.command == 0.0).all()


def test_height_command_is_restarted_on_reset(env):
  term = env.command_manager.get_term("base_height")
  term.command[:] = -0.2
  ids = torch.tensor([0], device=env.device)
  env.command_manager.reset(ids)
  assert term.command[0, 0] == 0.0
  assert (term.command[1:, 0] == -0.2).all()


def test_nominal_height_and_measurement_match_the_leg_length(env):
  """Height above the feet is the nominal one at default and follows the leg length."""
  term = env.observation_manager.get_term_cfg("critic", "base_height")
  nominal = env.reward_manager.get_term_cfg("base_height").params["nominal_height"]
  for offset in (0.0, -0.1, -MAX_SQUAT):
    _set_leg_lengths(env, offset)
    height = term.func(env, **term.params)
    assert height.shape == (env.num_envs, 1)
    expected = torch.full_like(height, nominal + offset)
    torch.testing.assert_close(height, expected, atol=5e-3, rtol=0.0)


def test_rewards_favour_the_commanded_height_when_standing(env):
  """At a squat command, squatting must beat staying up, in every height reward."""
  term = env.command_manager.get_term("base_height")
  env.command_manager.get_term("twist").vel_command_b[:] = 0.0
  _set_standing(env, torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
  for commanded, other in ((-0.2, 0.0), (0.0, -0.2)):
    term.command[:] = commanded
    _set_leg_lengths(env, commanded)
    good = {name: _reward(env, name) for name in ("base_height", "pose")}
    _set_leg_lengths(env, other)
    bad = {name: _reward(env, name) for name in ("base_height", "pose")}
    for name in good:
      assert (good[name] > 0.95).all(), (name, commanded)
      assert (bad[name] < 0.2).all(), (name, commanded)


def test_height_reward_ignores_walking_envs(env):
  """The gait keeps its freedom: no height tracking while walking."""
  _set_standing(env, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
  _set_leg_lengths(env, 0.0)
  assert (_reward(env, "base_height") == 0.0).all()


def test_pose_reward_does_not_change_the_default_pose(env):
  """The shifted target must not leak into the robot's default joint positions."""
  robot = env.scene["robot"]
  before = robot.data.default_joint_pos.clone()
  env.command_manager.get_term("base_height").command[:] = -0.2
  _reward(env, "pose")
  torch.testing.assert_close(robot.data.default_joint_pos, before)


def test_squat_is_reachable():
  """The deepest leg length is inside the soft limits of the leg length joints."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(("leg_.*_length_joint",))
    low = robot.data.default_joint_pos[:, ids] - MAX_SQUAT
    assert (low > robot.data.soft_joint_pos_limits[:, ids, 0]).all()
  finally:
    env.close()


@pytest.mark.parametrize("task", (TASK, ROUGH_TASK))
def test_height_task_extends_the_payload_task(task):
  """Same box and arm handling; the height command is observed and standing is longer."""
  base = load_env_cfg(BASE_TASK)
  cfg = load_env_cfg(task)
  for name in ("payload_mass", "payload_mass_change", "payload_com"):
    assert cfg.events[name] == base.events[name], name
  assert "base_height_command" in cfg.observations["actor"].terms
  assert "base_height_command" in cfg.observations["critic"].terms
  assert "base_height" in cfg.observations["critic"].terms
  assert "base_height" not in cfg.observations["actor"].terms  # Not measured on robot.
  # Commands are computed in order: base_height reads who stands from twist.
  names = list(cfg.commands)
  assert names.index("twist") < names.index("base_height")
  assert cfg.commands["base_height"].offset_range == (-MAX_SQUAT, 0.0)
  assert cfg.commands["twist"].resampling_time_range[0] >= 5.0
  # The original task is unchanged, so its checkpoints keep working.
  assert "base_height" not in base.commands
  assert "base_height" not in base.rewards
