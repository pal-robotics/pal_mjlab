"""The WBC task's own domain randomization: the drives' strength."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["actuator_strength", "actuator_strength_scales", "actuator_ctrl_ids"]


def actuator_ctrl_ids(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """The model's actuator of each of ``asset_cfg``'s joints, in their order."""
  asset: Entity = env.scene[asset_cfg.name]
  ctrl = {
    name: int(i)
    for actuator in asset.actuators
    for name, i in zip(actuator.target_names, actuator.global_ctrl_ids, strict=True)
  }
  ids = asset_cfg.joint_ids
  joints = list(range(len(asset.joint_names)))[ids] if isinstance(ids, slice) else ids
  return torch.tensor([ctrl[asset.joint_names[int(j)]] for j in joints], device=env.device)


@requires_model_fields("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
def actuator_strength(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kp_range: tuple[float, float],
  kd_range: tuple[float, float],
  effort_range: tuple[float, float],
  asset_cfg: SceneEntityCfg,
  shared_gain_range: tuple[float, float] = (1.0, 1.0),
) -> None:
  """Scale the PD gains and the torque limit of each joint's position actuator by factors
  drawn per env and joint. ``shared_gain_range``: one more factor per env, on the kp and kd
  of all the joints together, as drives that all deliver less torque than commanded:
  independent factors average out over the joints and never give it.

  Chosen by joint: mjlab's ``dr.pd_gains`` and ``dr.effort_limits`` index actuator groups,
  not the actuators ``actuator_names`` finds."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  rows = env_ids.to(env.device, dtype=torch.long)[:, None]
  ctrl = actuator_ctrl_ids(env, asset_cfg)
  shape = (len(env_ids), len(ctrl))
  kp, kd, effort = (
    torch.empty(shape, device=env.device).uniform_(*r)
    for r in (kp_range, kd_range, effort_range)
  )
  shared = torch.empty((len(env_ids), 1), device=env.device).uniform_(*shared_gain_range)
  kp, kd = kp * shared, kd * shared
  model, default = env.sim.model, env.sim.get_default_field
  gain, bias = default("actuator_gainprm")[ctrl], default("actuator_biasprm")[ctrl]
  force = default("actuator_forcerange")[ctrl]
  model.actuator_gainprm[rows, ctrl, 0] = gain[:, 0] * kp
  model.actuator_biasprm[rows, ctrl, 1] = bias[:, 1] * kp
  model.actuator_biasprm[rows, ctrl, 2] = bias[:, 2] * kd
  model.actuator_forcerange[rows, ctrl, 0] = force[:, 0] * effort
  model.actuator_forcerange[rows, ctrl, 1] = force[:, 1] * effort


def actuator_strength_scales(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """The kp, kd and torque limit factors in the model, each (num_envs, joints); ones where
  nothing randomizes them."""
  ctrl = actuator_ctrl_ids(env, asset_cfg)

  def scale(field: str, column: int) -> torch.Tensor:
    value = getattr(env.sim.model, field)[..., ctrl, column]
    nominal = env.sim.get_default_field(field)[ctrl, column]
    return (value / nominal).expand(env.num_envs, len(ctrl))

  return (
    scale("actuator_gainprm", 0),
    scale("actuator_biasprm", 2),
    scale("actuator_forcerange", 1),
  )
