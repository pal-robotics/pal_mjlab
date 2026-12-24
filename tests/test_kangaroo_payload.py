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

