"""Tests for the collision-free arm pose library (grippers model)."""

import re
from dataclasses import replace

import numpy as np
import pytest
from mjlab.entity import Entity
from pal_mjlab.robots import get_kangaroo_grippers_robot_cfg
from pal_mjlab.tasks.velocity.mdp.arm_poses import _ArmFk, build_arm_pose_library
from pal_mjlab.tasks.velocity.mdp.commands import _kangaroo_grippers_library


@pytest.fixture(scope="module")
def setup():
  robot_cfg = get_kangaroo_grippers_robot_cfg()
  spec = Entity(robot_cfg).spec.copy()
  for exclude in list(spec.excludes):
    if "terrain" in (exclude.bodyname1, exclude.bodyname2):
      spec.delete(exclude)
  model = spec.compile()
  names = [model.joint(j).name for j in range(model.njnt)]
  default_q = {
    n: v
    for n in names
    for k, v in robot_cfg.init_state.joint_pos.items()
    if re.fullmatch(k, n)
  }
  cfg = replace(
    _kangaroo_grippers_library(),
    num_samples=6000,
    num_box=50,
    num_one_hand=50,
    num_free=50,
  )
  lib = build_arm_pose_library(model, cfg, default_q, seed=0)
  return model, cfg, default_q, lib


def test_mirror_signs(setup):
  *_, lib = setup
  np.testing.assert_array_equal(lib["mirror_signs"], [-1, 1, -1, 1, -1, 1, 1])


def test_poses_are_valid_and_in_their_regions(setup):
  model, cfg, default_q, lib = setup
  fk = _ArmFk(model, cfg, default_q)
  for name, region_check in (
    ("box", lambda pl, pr: cfg.box_region.contains(np.stack([pl, pr])).all()),
    ("one_hand_left", lambda pl, pr: cfg.hand_region.contains(pl[None]).all()),
    ("one_hand_right", lambda pl, pr: cfg.hand_region.contains(pr[None]).all()),
    ("free", lambda pl, pr: True),
  ):
    poses = lib[name]
    assert len(poses) > 0
    for q in poses[:20]:
      ok, pl, pr = fk.evaluate(q[:7], q[7:])
      assert ok, f"{name} pose in collision"
      assert fk.clear_of_legs(pl) and fk.clear_of_legs(pr)
      # Box poses get a little noise on the right arm: check the left hand only
      # strictly, the right one with a tolerance.
      if name == "box":
        assert cfg.box_region.contains(pl[None]).all()
        assert np.abs(pr[0] - pl[0]) < 0.15 and np.abs(pr[2] - pl[2]) < 0.15
      else:
        assert region_check(pl, pr)


def test_free_includes_default_pose(setup):
  model, cfg, default_q, lib = setup
  fk = _ArmFk(model, cfg, default_q)
  default = np.concatenate([fk.default["left"], fk.default["right"]])
  np.testing.assert_allclose(lib["free"][0], default)
