"""Custom curriculum terms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.curriculum_manager import CurriculumTermCfg


class command_curriculum:
  """Set fields on one or more command term configs based on training steps.

  The command counterpart of mjlab's ``reward_curriculum``: each stage has a
  ``step`` threshold plus the command cfg fields to set once
  ``env.common_step_counter`` reaches it. Later stages win. Commands read
  their cfg when they resample, so a change shows up at each env's next
  resample.

  Params:
    command_names: Names of the command terms to update.
    stages: Stages in nondecreasing ``step`` order, e.g.
      ``[{"step": 0, "rel_base_position": 1.0}, {"step": 240000, "rel_base_position": 0.1}]``.

  Raises:
    ValueError: If the stages are not in nondecreasing step order.
    AttributeError: If a stage sets a field the command cfg does not have.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    stages: list[dict[str, Any]] = cfg.params["stages"]
    self._term_cfgs = [
      env.command_manager.get_term_cfg(name) for name in cfg.params["command_names"]
    ]
    if any(b["step"] < a["step"] for a, b in zip(stages, stages[1:], strict=False)):
      raise ValueError(
        f"Curriculum stages must be in nondecreasing step order: {stages}"
      )
    for term_cfg in self._term_cfgs:
      for key in {k for s in stages for k in s} - {"step"}:
        if not hasattr(term_cfg, key):
          raise AttributeError(
            f"Command cfg {type(term_cfg).__name__} has no field '{key}'."
          )
    self._stages = stages

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    command_names: tuple[str, ...],
    stages: list[dict[str, Any]],
  ) -> dict[str, torch.Tensor]:
    del env_ids, command_names, stages
    log: dict[str, torch.Tensor] = {}
    for stage in self._stages:
      if env.common_step_counter >= stage["step"]:
        for key, value in stage.items():
          if key == "step":
            continue
          for term_cfg in self._term_cfgs:
            setattr(term_cfg, key, value)
          log[key] = torch.tensor(value)
    return log
