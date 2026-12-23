"""A supermimic controller read from its ONNX file answers as that file does."""

import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from pal_mjlab.tasks.manipulation.mdp.controller import (
  STORED_CONTROLLERS,
  WholeBodyController,
  find_controller,
)

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)


@pytest.mark.parametrize("name", ["wbc_v2009", "wbc_v2011", "wbc_v2008"])
def test_it_answers_as_its_file(name) -> None:
  controller = WholeBodyController(name)
  [path] = find_controller(name).glob("*.onnx")
  file = ReferenceEvaluator(str(path))
  observations = 3 * torch.randn(4, controller.num_inputs)

  answers = controller(observations)

  for observation, answer in zip(observations, answers, strict=True):
    [expected] = file.run(None, {"obs": observation[None].numpy()})
    assert answer.numpy() == pytest.approx(expected[0], abs=1e-4)


def test_it_knows_what_the_robot_needs() -> None:
  controller = WholeBodyController("wbc_v2009")

  assert controller.control_dt == 0.02
  assert len(controller.joint_names) == 28
  assert controller.stiffness["leg_left_1_joint"] == 120.903
  assert controller.damping["leg_left_1_joint"] == 21.991
  assert len(controller.goal_joint_names) == 16
  assert not any("leg" in name for name in controller.goal_joint_names)
  assert controller.observation_names[-2:] == (
    "velocity_command",
    "base_height_command",
  )
  assert controller.target_ramp
  assert not WholeBodyController("wbc_v2011").target_ramp


def test_a_folder_does_as_well_as_a_name() -> None:
  folder = find_controller("wbc_v2009")

  assert folder.name == "wbc_v2009_mjlab"
  assert find_controller(str(folder)) == folder


def test_an_unknown_name_says_which_there_are() -> None:
  with pytest.raises(FileNotFoundError, match="wbc_v2009"):
    find_controller("wbc_v9999")


def test_a_network_it_does_not_reproduce_is_refused(tmp_path) -> None:
  folder = find_controller("wbc_v2009")
  [path] = folder.glob("*.onnx")
  model = onnx.load(path)
  [squash] = [node for node in model.graph.node if node.op_type == "Tanh"]
  squash.op_type = "Sigmoid"
  onnx.save(model, tmp_path / "other.onnx")
  (tmp_path / "env.yaml").symlink_to(folder / "env.yaml")

  with pytest.raises(ValueError, match="does not answer as"):
    WholeBodyController(str(tmp_path))
