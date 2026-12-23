"""mjlab's runner for manipulation, for policies whose actions move targets."""

from collections.abc import Sequence

import torch
from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner


class TargetRunner(ManipulationOnPolicyRunner):
  """With every checkpoint it saves the policy as an ONNX file, which says what goes in and
  what comes out.

  mjlab's own description is for a single action "joint_pos" and a group "actor".
  """

  def get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
    env = self.env.unwrapped
    observations, actions = env.observation_manager.active_terms, env.action_manager
    terms = [actions.get_term(name) for name in actions.active_terms]
    lows, highs = zip(*(term.command_range for term in terms), strict=True)
    speeds = [term.max_step / env.step_dt for term in terms]
    return {
      "run_path": run_name,
      "observation_names": [
        name
        for group in self.cfg["obs_groups"]["actor"]
        for name in observations[group]
      ],
      "action_names": [name for term in terms for name in term.command_names],
      "action_kinds": [term.command_kind for term in terms for _ in term.command_names],
      # What the commands -1 and 1 stand for, and how fast the targets move at most.
      "action_low": _as_text(lows),
      "action_high": _as_text(highs),
      "action_max_speeds": _as_text(speeds),
    }


def _as_text(parts: Sequence[torch.Tensor]) -> list[str]:
  """mjlab writes numbers with three decimals only."""
  return [f"{value:.6g}" for value in torch.cat(list(parts)).tolist()]
