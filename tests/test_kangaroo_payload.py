"""Payload (held box) variant of the flat Leg-Pelvis Kangaroo task."""

import re

import numpy as np
import pal_mjlab.tasks  # noqa: F401  # Populates the task registry.
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from pal_mjlab.robots import get_kangaroo_payload_spec

TASK = "Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated"
ROUGH_TASK = "Mjlab-Velocity-Rough-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated"
MAX_BOX_MASS = 5.0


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


def test_payload_box_is_often_absent():
  """Walking without a box (mass exactly 0) is a large share of the training."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 256
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    total = _payload_masses(env).sum(dim=-1)
    empty = (total == 0.0).float().mean().item()
    assert 0.25 < empty < 0.55, empty
    assert total.max() > 0.8 * MAX_BOX_MASS  # Heavier boxes than the real 3 kg.
  finally:
    env.close()


def test_pick_place_happens_only_in_standing_envs():
  """Mid-episode box changes and arm motions only happen while told to stand."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 64
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    standing = torch.arange(env.num_envs, device=env.device) % 2 == 0
    env.command_manager.get_term("twist").is_standing_env[:] = standing
    arm = env.action_manager.get_term("arm_hold")
    mass_before = _payload_masses(env).clone()
    target_before = arm._target.clone()

    # A dt longer than the max interval triggers the event in every env.
    env.event_manager.apply(mode="interval", dt=100.0)
    mass_after = _payload_masses(env)

    torch.testing.assert_close(mass_after[~standing], mass_before[~standing])
    torch.testing.assert_close(arm._target[~standing], target_before[~standing])
    assert not torch.allclose(mass_after[standing], mass_before[standing])
    changed = (arm._target[standing] != target_before[standing]).any(dim=-1)
    assert changed.all()  # Every pick / place moves the arms.
    torch.testing.assert_close(mass_after[:, 0], mass_after[:, 1])
    total = mass_after.sum(dim=-1)
    assert (total >= 0.0).all() and (total <= MAX_BOX_MASS).all()
  finally:
    env.close()


# Waypoints of the robot's scripted arm motions, joints 1-4 of the left arm (the
# right arm mirrors joints 1 and 3).
DEFAULT_POSE = (0.24, 1.32, 1.57, 0.8)
BOX_OPEN_POSE = (-0.6589, 0.5076, 2.4447, 1.2894)
BOX_PICK_POSES = (  # From closing on the box to lifted.
  (-0.3643, 0.9727, 2.1277, 1.5839),
  (-0.3624, 0.9655, 2.097, 1.6287),
  (-0.3651, 0.9597, 2.0697, 1.6698),
  (-0.3725, 0.9548, 2.046, 1.7076),
  (-0.3844, 0.9508, 2.0256, 1.742),
  (-0.4006, 0.9478, 2.0083, 1.7731),
)


def _in_pose_ranges(env, joint_pos, pose: str) -> torch.Tensor:
  """Whether each env's arm joints (``arm_hold`` order) lie in the ranges of a pose."""
  params = env.event_manager.get_term_cfg("payload_mass").params
  names = _arm_names(env)
  inside = torch.ones(len(joint_pos), dtype=torch.bool, device=joint_pos.device)
  for pattern, (low, high) in params["arm_ranges"][pose].items():
    cols = [k for k, name in enumerate(names) if re.fullmatch(pattern, name)]
    q = joint_pos[:, cols]
    inside &= ((q >= low - 1e-5) & (q <= high + 1e-5)).all(dim=-1)
  return inside


def _arm_names(env) -> list[str]:
  ids = env.action_manager.get_term("arm_hold").joint_ids
  return [env.scene["robot"].joint_names[i] for i in ids.tolist()]


def _both_arms(env, left_pose: tuple[float, ...]) -> torch.Tensor:
  q = []
  for name in _arm_names(env):
    _, side, joint, _ = name.split("_")
    mirrored = side == "right" and joint in ("1", "3")
    q.append(left_pose[int(joint) - 1] * (-1.0 if mirrored else 1.0))
  return torch.tensor([q], device=env.device)


def test_arm_poses_cover_scripted_motions():
  """Every waypoint of the robot's arm motions is trained, both at reset and on pick / place."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 512
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    robot = env.scene["robot"]
    arm = env.action_manager.get_term("arm_hold")

    assert _in_pose_ranges(env, _both_arms(env, DEFAULT_POSE), "default").all()
    assert _in_pose_ranges(env, _both_arms(env, BOX_OPEN_POSE), "open").all()
    for pose in BOX_PICK_POSES:
      assert _in_pose_ranges(env, _both_arms(env, pose), "carry").all(), pose

    def check(joint_pos):
      has_box = _payload_masses(env).sum(dim=-1) > 0.0
      in_pose = {
        name: _in_pose_ranges(env, joint_pos, name)
        for name in ("default", "open", "carry")
      }
      assert in_pose["carry"][has_box].all()  # A box is only held in the carry pose.
      empty = {name: ok[~has_box].float().mean() for name, ok in in_pose.items()}
      assert min(empty.values()) > 0.05, empty
      assert empty["default"] > 0.4, empty  # Box-free walking mostly uses the default.
      torch.testing.assert_close(sum(empty.values()), torch.ones_like(empty["open"]))
      limits = robot.data.joint_pos_limits[:, arm.joint_ids]
      assert ((joint_pos >= limits[..., 0]) & (joint_pos <= limits[..., 1])).all()

    check(robot.data.joint_pos[:, arm.joint_ids])
    torch.testing.assert_close(arm.hold_pos, robot.data.joint_pos[:, arm.joint_ids])

    env.command_manager.get_term("twist").is_standing_env[:] = True
    env.event_manager.apply(mode="interval", dt=100.0)
    check(arm._target)
  finally:
    env.close()


def test_arm_poses_do_not_penalize_the_policy():
  """The scripted arms may pass their soft limits; the policy cannot act on that."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    robot = env.scene["robot"]
    ids = (
      env.reward_manager.get_term_cfg("dof_pos_limits").params["asset_cfg"].joint_ids
    )
    names = [robot.joint_names[i] for i in ids]
    assert names and not any(name.startswith("arm_") for name in names)
    assert any(name.startswith("leg_") for name in names)
    assert any(name.startswith("pelvis_") for name in names)
  finally:
    env.close()


def test_payload_is_centred_at_default_arm_pose():
  """The two payload masses mirror each other across the base's sagittal plane."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1
  del cfg.events["payload_mass"]  # Keep the arms at their default (deployed) pose.
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(("payload_left", "payload_right"))
    pos_w = robot.data.body_link_pos_w[0, ids] - robot.data.root_link_pos_w[0]
    quat = robot.data.root_link_quat_w[0].expand(2, 4)
    left, right = quat_apply_inverse(quat, pos_w)
    mirrored_right = right * torch.tensor([1.0, -1.0, 1.0], device=right.device)
    torch.testing.assert_close(left, mirrored_right, atol=2e-3, rtol=0.0)
  finally:
    env.close()


def test_arm_hold_ramps_to_new_target():
  """A new arm target is reached at a bounded joint speed, like a scripted arm motion."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    arm = env.action_manager.get_term("arm_hold")
    start = arm.hold_pos.clone()
    target = start.clone()
    target[0] += 1.0
    arm.set_target(torch.tensor([0], device=env.device), target[[0]])

    zero_action = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
    env.step(zero_action)
    max_step = arm.cfg.max_joint_vel * env.step_dt
    step = (arm.hold_pos - start).abs()
    assert step[0].max() > 0.0
    assert step[0].max() <= max_step + 1e-6
    torch.testing.assert_close(arm.hold_pos[1], start[1])  # Other env untouched.

    for _ in range(int(1.0 / max_step) + 2):
      env.step(zero_action)
    torch.testing.assert_close(arm.hold_pos[0], target[0])
  finally:
    env.close()


def test_payload_com_sits_at_payload_body():
  """The box mass is at the ``ee_weight_*`` site, not offset a second time."""
  spec = get_kangaroo_payload_spec()
  for side in ("left", "right"):
    np.testing.assert_allclose(spec.body(f"payload_{side}").ipos, 0.0)

  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    robot = env.scene["robot"]
    local_ids, _ = robot.find_bodies(("payload_left", "payload_right"))
    ids = robot.indexing.body_ids[local_ids]
    np.testing.assert_allclose(env.sim.mj_model.body_ipos[ids.cpu().numpy()], 0.0)
  finally:
    env.close()


def test_payload_com_is_randomized_per_hand():
  """Box size / grip varies: each hand's payload COM moves up to 5 cm, per reset."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 16
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    robot = env.scene["robot"]
    local_ids, _ = robot.find_bodies(("payload_left", "payload_right"))
    ids = robot.indexing.body_ids[local_ids]
    for _ in range(3):  # Offsets must not accumulate over resets.
      env.reset()
      ipos = env.sim.model.body_ipos[:, ids]
      assert ipos.abs().max() <= 0.05 + 1e-6
    assert ipos.std(dim=0).min() > 0.0  # Varies per env, on every axis.
    assert not torch.allclose(ipos[:, 0], ipos[:, 1])  # Independent per hand.
  finally:
    env.close()


def test_rough_payload_task_matches_flat_payload_setup():
  """The rough variant trains the same box, arm and mass handling on rough terrain."""
  flat = load_env_cfg(TASK)
  rough = load_env_cfg(ROUGH_TASK)
  assert rough.scene.terrain is not None
  assert rough.scene.terrain.terrain_type == "generator"
  for name in ("payload_mass", "payload_mass_change", "payload_com"):
    assert rough.events[name] == flat.events[name], name
  assert rough.rewards["dof_pos_limits"] == flat.rewards["dof_pos_limits"]
  assert rough.actions["arm_hold"] == flat.actions["arm_hold"]
  for group in ("actor", "critic"):
    assert "payload_mass" in rough.observations[group].terms
  robot = rough.scene.entities["robot"]
  assert robot.spec_fn is get_kangaroo_payload_spec
