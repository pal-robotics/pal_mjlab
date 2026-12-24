"""Payload (held box) variant of the flat Leg-Pelvis Kangaroo task."""

import numpy as np
import pal_mjlab.tasks  # noqa: F401  # Populates the task registry.
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from pal_mjlab.robots import get_kangaroo_payload_spec

TASK = "Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated"
MAX_BOX_MASS = 3.0


def test_payload_bodies_sit_at_ee_weight_sites():
  spec = get_kangaroo_payload_spec()
  for side in ("left", "right"):
    body = spec.body(f"payload_{side}")
    assert body.parent.name == f"arm_{side}_4_link"
    np.testing.assert_allclose(body.pos, spec.site(f"ee_weight_{side}").pos)
    assert not body.geoms  # Must never collide.


def test_payload_mass_is_randomized_and_observed():
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 16
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    robot = env.scene["robot"]
    local_ids, _ = robot.find_bodies(("payload_left", "payload_right"))
    global_ids = robot.indexing.body_ids[local_ids]
    masses = env.sim.model.body_mass[:, global_ids]

    # Box mass is split equally between the hands.
    torch.testing.assert_close(masses[:, 0], masses[:, 1])
    total = masses.sum(dim=-1)
    assert (total >= 0.0).all() and (total <= MAX_BOX_MASS).all()
    assert total.std() > 0.0  # Randomized per env.

    term = env.observation_manager.get_term_cfg("critic", "payload_mass")
    torch.testing.assert_close(term.func(env, **term.params).squeeze(-1), total)
    assert "payload_mass" in env.observation_manager.active_terms["actor"]
  finally:
    env.close()


def _payload_masses(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot = env.scene["robot"]
  local_ids, _ = robot.find_bodies(("payload_left", "payload_right"))
  return env.sim.model.body_mass[:, robot.indexing.body_ids[local_ids]]


def test_payload_mass_changes_within_episode():
  """Picking up / putting down the box mid-episode is trained via an interval event."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 16
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    before = _payload_masses(env).clone()
    # A dt longer than the max interval triggers the event in every env.
    env.event_manager.apply(mode="interval", dt=100.0)
    after = _payload_masses(env)

    assert not torch.allclose(before, after)
    torch.testing.assert_close(after[:, 0], after[:, 1])
    total = after.sum(dim=-1)
    assert (total >= 0.0).all() and (total <= MAX_BOX_MASS).all()
  finally:
    env.close()


def test_arm_reset_offsets_cross_default_pose():
  """The deployed default arm pose must lie inside the randomized reset range."""
  cfg = load_env_cfg(TASK)
  for name in ("reset_arm_joints", "reset_arm_2_joints"):
    low, high = cfg.events[name].params["position_range"]
    assert low < 0.0 < high, name
