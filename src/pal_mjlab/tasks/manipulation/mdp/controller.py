"""A whole-body controller that supermimic trained, read from the ONNX file that runs on
the robot and rebuilt in PyTorch, to run it for every environment on the GPU."""

from pathlib import Path

import numpy as np
import onnx
import torch
import yaml
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator
from torch import nn

STORED_CONTROLLERS = Path(
  "~/exchange/good_rl_ws/src/pal_physical_ai_models/pal_kangaroo_policies/models"
).expanduser()
"""Where a controller is looked up by its name."""


def find_controller(controller: str) -> Path:
  """The folder of a controller, from its name (`wbc_v2009`) or from the folder itself."""
  folder = Path(controller).expanduser()
  if folder.is_dir():
    return folder
  stored = {p.name: p for p in sorted(STORED_CONTROLLERS.glob("*/wbc/*_mjlab"))}
  if f"{controller}_mjlab" not in stored:
    names = ", ".join(name.removesuffix("_mjlab") for name in stored) or "none"
    raise FileNotFoundError(
      f"{controller} is neither a folder nor in {STORED_CONTROLLERS}, which has: {names}"
    )
  return stored[f"{controller}_mjlab"]


class WholeBodyController(nn.Module):
  """Maps pal_policy_controller's observations, (n, num_inputs), to actions, (n, joints).

  What the file says of itself is in the attributes; see supermimic's `export_pal.py`.
  """

  def __init__(self, controller: str) -> None:
    super().__init__()
    folder = find_controller(controller)
    self.name = folder.name.removesuffix("_mjlab")
    [path] = folder.glob("*.onnx")
    model = onnx.load(path)
    self._read_metadata({p.key: p.value for p in model.metadata_props})
    self.target_ramp = _target_ramp(folder / "env.yaml")
    self._read_network(model.graph)
    self._check_against(model)

  def forward(self, observations: torch.Tensor) -> torch.Tensor:
    inputs = observations[:, self.order]
    normal = (inputs - self.mean) / self.std
    sensors, goal = normal.tensor_split([self.num_sensors], 1)
    return self.decoder(torch.cat([torch.tanh(self.encoder(goal)), sensors], 1))

  def _read_metadata(self, metadata: dict[str, str]) -> None:
    def names(key: str) -> tuple[str, ...]:
      return tuple(metadata[key].split(","))

    def by_joint(key: str, joints: tuple[str, ...]) -> dict[str, float]:
      return dict(zip(joints, map(float, metadata[key].split(",")), strict=True))

    self.control_dt = float(metadata["control_dt"])
    self.joint_names = names("action_joint_names")
    self.action_scale = by_joint("action_scale", self.joint_names)
    self.action_offset = by_joint("action_offset", self.joint_names)
    self.default_joint_pos = by_joint("default_joint_pos", names("joint_names"))
    self.stiffness = by_joint("joint_stiffness", names("joint_names"))
    self.damping = by_joint("joint_damping", names("joint_names"))
    self.observation_names = names("observation_names")
    self.goal_joint_names = names("goal_joint_names")
    self.goal_frames = int(metadata["goal_num_future_frames"])
    self.goal_dt = int(metadata["goal_frame_stride"]) * self.control_dt

  def _read_network(self, graph: onnx.GraphProto) -> None:
    weights = {
      w.name: torch.from_numpy(numpy_helper.to_array(w).copy())
      for w in graph.initializer
    }
    # The normalizers divide by a constant that has no name of its own.
    divisors = {n.output[0]: n.input[1] for n in graph.node if n.op_type == "Div"}

    def normalizer(part: str) -> tuple[torch.Tensor, torch.Tensor]:
      std = divisors[f"/actor/{part}_normalizer/Div_output_0"]
      return weights[f"actor.{part}_normalizer._mean"], weights[std]

    (mean, std), (goal_mean, goal_std) = normalizer("obs"), normalizer("goal")
    self.num_sensors = mean.shape[1]
    self.register_buffer("order", weights["_index"])
    self.register_buffer("mean", torch.cat([mean, goal_mean], 1))
    self.register_buffer("std", torch.cat([std, goal_std], 1))
    self.num_inputs = len(self.order)
    self.encoder = _mlp(weights, "actor.encoder")
    self.decoder = _mlp(weights, "actor.decoder")
    self.requires_grad_(False)

  def _check_against(self, model: onnx.ModelProto) -> None:
    observation = torch.linspace(-2, 2, self.num_inputs)[None]
    [expected] = ReferenceEvaluator(model).run(None, {"obs": observation.numpy()})
    error = np.abs(self(observation).numpy() - expected).max()
    if not error < 1e-4:
      raise ValueError(
        f"rebuilt in PyTorch, {self.name} does not answer as its file: {error:.1e} apart"
      )


def _mlp(weights: dict[str, torch.Tensor], name: str) -> nn.Sequential:
  """Linear layers, each but the last with a layer norm and a GELU behind it."""
  layers: list[nn.Module] = []
  while f"{name}.{len(layers)}.weight" in weights:
    for kind in (nn.Linear, nn.LayerNorm):
      weight = weights.get(f"{name}.{len(layers)}.weight")
      if weight is None:
        return nn.Sequential(*layers)
      layer = kind(*reversed(weight.shape))
      layer.load_state_dict(
        {"weight": weight, "bias": weights[f"{name}.{len(layers)}.bias"]}
      )
      layers.append(layer)
    layers.append(nn.GELU())
  return nn.Sequential(*layers)


class _RunParamsLoader(yaml.SafeLoader):
  """Reads a run's parameters without the Python objects in them."""


def _plain(loader: yaml.SafeLoader, tag: str, node: yaml.Node):
  del tag
  if isinstance(node, yaml.MappingNode):
    return loader.construct_mapping(node, deep=True)
  if isinstance(node, yaml.SequenceNode):
    return loader.construct_sequence(node, deep=True)
  return loader.construct_scalar(node)


_RunParamsLoader.add_multi_constructor("", _plain)


def _target_ramp(params: Path) -> bool:
  """Whether the controller learned with targets that ramp, which its ONNX file lacks."""
  trained = yaml.load(params.read_text(), Loader=_RunParamsLoader)
  return trained["actions"]["joint_pos"]["target_ramp"]
