"""Tests for the staged command curriculum and its use in the leg+pelvis tasks."""

from types import SimpleNamespace

import pytest
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from pal_mjlab.tasks.velocity import mdp
from pal_mjlab.tasks.velocity.kangaroo.env_cfgs import (
  pal_kangaroo_leg_and_pelvis_control_only_flat_env_cfg,
  pal_kangaroo_leg_and_pelvis_control_only_rough_env_cfg,
)

ARM_COMMANDS = ("arm_left_command", "arm_right_command")
STAGES = [
  {"step": 0, "rel_base_position": 1.0},
  {"step": 100, "rel_base_position": 0.1},
]


def _make(stages, command_names=ARM_COMMANDS):
  term_cfgs = {name: SimpleNamespace(rel_base_position=0.1) for name in ARM_COMMANDS}
  env = SimpleNamespace(
    common_step_counter=0,
    command_manager=SimpleNamespace(get_term_cfg=term_cfgs.__getitem__),
  )
  params = {"command_names": command_names, "stages": stages}
  term = mdp.command_curriculum(CurriculumTermCfg(func=None, params=params), env)
  return env, term, term_cfgs, params


def test_command_curriculum_applies_stage_reached_by_step_counter():
  env, term, term_cfgs, params = _make(STAGES)

  log = term(env, None, **params)
  assert all(c.rel_base_position == 1.0 for c in term_cfgs.values())
  assert log["rel_base_position"].item() == 1.0

  env.common_step_counter = 100
  term(env, None, **params)
  assert all(c.rel_base_position == 0.1 for c in term_cfgs.values())


def test_command_curriculum_rejects_unknown_field():
  with pytest.raises(AttributeError):
    _make([{"step": 0, "typo_field": 1.0}])


def test_command_curriculum_rejects_unordered_stages():
  with pytest.raises(ValueError):
    _make(list(reversed(STAGES)))


@pytest.mark.parametrize(
  "make_cfg",
  [
    pal_kangaroo_leg_and_pelvis_control_only_flat_env_cfg,
    pal_kangaroo_leg_and_pelvis_control_only_rough_env_cfg,
  ],
)
def test_leg_pelvis_arm_commands_enabled_after_10k_iterations(make_cfg):
  term = make_cfg().curriculum["arm_commands"]
  assert term.func is mdp.command_curriculum
  assert set(term.params["command_names"]) == set(ARM_COMMANDS)
  # 24 env steps per PPO iteration (pal_kangaroo_ppo_runner_cfg.num_steps_per_env).
  assert term.params["stages"] == [
    {"step": 0, "rel_base_position": 1.0},
    {"step": 10_000 * 24, "rel_base_position": 0.1},
  ]
  # Play has no training step counter, so the arm commands must be live there.
  assert "arm_commands" not in make_cfg(play=True).curriculum
