"""The grippers follow their action, at its speed."""

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from pal_mjlab.tasks.manipulation.mdp.actions import GripperActionCfg, action_target
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from test_upper_body_action import standing_env_cfg

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

FINGERS = ("gripper_left_finger_joint", "gripper_right_finger_joint")


@pytest.fixture(scope="module")
def standing():
  """Two robots without anything around them."""
  cfg = standing_env_cfg()
  cfg.actions = {
    "upper_body": cfg.actions["upper_body"],
    "grippers": GripperActionCfg(),
  }
  env = ManagerBasedRlEnv(cfg, get_test_device())
  yield env
  env.close()


def test_a_command_names_the_opening_and_the_gripper_goes_there(standing) -> None:
  standing.reset()
  term = standing.action_manager.get_term("grippers")
  action = torch.zeros((2, 18))
  assert term.action_dim == 2
  assert action_target(standing, "grippers").cpu() == pytest.approx(0.07)

  def move(left: float, right: float, steps: int) -> list[float]:
    action[:, 16:] = torch.tensor([left, right])
    for _ in range(steps):
      standing.step(action)
    return action_target(standing, "grippers")[0].tolist()

  # At 0.14 m/s. Zero wants it half open, and it stops there.
  assert move(-1.0, 0.0, 10) == pytest.approx([0.042, 0.042], abs=1e-5)
  assert move(-1.0, 0.0, 10) == pytest.approx([0.014, 0.035], abs=1e-5)
  assert move(-1.0, -1.0, 50) == pytest.approx([0.0, 0.0], abs=1e-7)
  fingers = standing.scene["robot"].find_joints(FINGERS, preserve_order=True)[0]
  opening = standing.scene["robot"].data.joint_pos[:, fingers]
  assert opening.abs().max() < 0.003
  assert move(5.0, 0.5, 10) == pytest.approx([0.028, 0.028], abs=1e-5)
  assert move(1.0, 0.5, 50) == pytest.approx([0.07, 0.0525], abs=1e-5)
