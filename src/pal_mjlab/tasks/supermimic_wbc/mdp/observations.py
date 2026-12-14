"""The WBC observations, as single definitions (``@imaginable``).

The goal is the WBC actor's command: the reference base height, base velocities and
gravity in the reference base frame, the reference joints (the upper body), and the
reference CoP-vs-CoM distance, at the target frame. It depends on the command state
alone, so the robot gets the same goal from its WBC interface at deployment.

The proprioception and the heading state are the generic single-definition terms
(``pal_mjlab/rl/supermimic/terms.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from pal_mjlab.rl.supermimic.imagination import Batch, ContextPart, imaginable
from pal_mjlab.tasks.supermimic_velocity.mdp.observations import velocity_context

from .events import actuator_ctrl_ids, actuator_strength_scales

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

  from .commands import WbcReference

__all__ = [
  "reference",
  "ref_base_height",
  "ref_base_lin_vel_b",
  "ref_base_ang_vel_b",
  "ref_gravity_b",
  "ref_joint_pos",
  "ref_joint_vel",
  "ref_cop_vs_com",
  "motion_root_pose_error",
  "motion_time_left",
  "wbc_context",
]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def reference(b: Batch) -> WbcReference:
  """The reference at the batch's command state, once per batch."""
  if "wbc_reference" not in b.memo:
    b.memo["wbc_reference"] = b.command_model.reference(b.c)
  return b.memo["wbc_reference"]


# Goal: the WBC command ----------------------------------------------------------------


@imaginable
def ref_base_height(b: Batch) -> torch.Tensor:
  """Reference base height above the env origin."""
  return reference(b).root_pos[:, 2:3]


@imaginable
def ref_base_lin_vel_b(b: Batch) -> torch.Tensor:
  """Reference base linear velocity in the reference base frame."""
  return reference(b).root_lin_vel_b


@imaginable
def ref_base_ang_vel_b(b: Batch) -> torch.Tensor:
  """Reference base angular velocity in the reference base frame."""
  return reference(b).root_ang_vel_b


@imaginable
def ref_gravity_b(b: Batch) -> torch.Tensor:
  """Gravity direction in the reference base frame."""
  quat = reference(b).root_quat
  gravity = torch.zeros_like(quat[:, :3])
  gravity[:, 2] = -1.0
  return quat_apply_inverse(quat, gravity)


@imaginable
def ref_joint_pos(b: Batch, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
  """Reference positions of ``asset_cfg``'s joints (the reference holds every robot
  joint, in the robot's order)."""
  return reference(b).joint_pos[:, asset_cfg.joint_ids]


@imaginable
def ref_joint_vel(b: Batch, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
  """Reference velocities of ``asset_cfg``'s joints."""
  return reference(b).joint_vel[:, asset_cfg.joint_ids]


@imaginable
def ref_cop_vs_com(b: Batch) -> torch.Tensor:
  """Planar distance from the reference CoM to the reference feet's midpoint."""
  return reference(b).cop_vs_com


# Critic: privileged ---------------------------------------------------------------------


@imaginable
def motion_root_pose_error(b: Batch) -> torch.Tensor:
  """Reference root position in the robot heading frame, and the yaw error."""
  return b.command_model.root_pose_error(b.c, b.qpos)


@imaginable
def motion_time_left(b: Batch) -> torch.Tensor:
  """Normalized steps left before the episode's end (the clip's, or a held pose's)."""
  return b.command_model.time_left(b.c)


# ξ: the sim context -------------------------------------------------------------------


def wbc_context(
  env: ManagerBasedRlEnv,
  friction_asset_cfg: SceneEntityCfg,
  bias_asset_cfg: SceneEntityCfg,
  com_asset_cfg: SceneEntityCfg,
  dof_asset_cfg: SceneEntityCfg,
  body_friction_asset_cfg: SceneEntityCfg,
  strength_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """ξ: the WBC task's domain randomization. Foot friction, encoder offsets, torso CoM
  offset, joint friction loss, damping and armature, IMU mounting error
  (``velocity_context``), then the friction of each randomized body geom, and
  the kp, kd and torque limit factors of ``strength_asset_cfg``'s joints."""
  asset: Entity = env.scene[body_friction_asset_cfg.name]
  geoms = asset.indexing.geom_ids[body_friction_asset_cfg.geom_ids]
  friction = env.sim.model.geom_friction[..., geoms, 0]
  friction = friction.expand(env.num_envs, len(geoms))
  base = velocity_context(
    env, friction_asset_cfg, bias_asset_cfg, com_asset_cfg, dof_asset_cfg
  )
  strength = actuator_strength_scales(env, strength_asset_cfg)
  return torch.cat([base, friction, *strength], dim=-1)


def _wbc_context_layout(
  env: ManagerBasedRlEnv,
  friction_asset_cfg: SceneEntityCfg,
  bias_asset_cfg: SceneEntityCfg,
  com_asset_cfg: SceneEntityCfg,
  dof_asset_cfg: SceneEntityCfg,
  body_friction_asset_cfg: SceneEntityCfg,
  strength_asset_cfg: SceneEntityCfg,
) -> dict[str, ContextPart]:
  layout = velocity_context.context_layout(  # type: ignore[attr-defined]
    env, friction_asset_cfg, bias_asset_cfg, com_asset_cfg, dof_asset_cfg
  )
  start = max(p.columns.stop for p in layout.values())
  asset: Entity = env.scene[body_friction_asset_cfg.name]
  n = len(asset.indexing.geom_ids[body_friction_asset_cfg.geom_ids])
  layout["body_friction"] = ContextPart(slice(start, start + n))
  start += n
  n = len(actuator_ctrl_ids(env, strength_asset_cfg))
  for name in ("kp_scale", "kd_scale", "effort_scale"):
    layout[name] = ContextPart(slice(start, start + n))
    start += n
  return layout


wbc_context.context_layout = _wbc_context_layout  # type: ignore[attr-defined]
