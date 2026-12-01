"""The WBC rewards, as single definitions (``@imaginable``).

Each is the WBC task's term with the same formula, written on a ``Batch`` so SuperMimic's
imagination computes it exactly as the env does. The robot's bodies come from the batch's
FK, the reference from the command model at the command state the step targeted. The
joint terms compare the joints the state holds (the actuated ones; the knee linkage
follows from the leg length).

The tracking errors are BeyondMimic's (``tasks/supermimic/mdp/tracking.py``), as mjlab's
tracking rewards the WBC task uses.
"""

from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values
from mjlab.utils.lab_api.math import quat_apply_inverse

from pal_mjlab.rl.supermimic.imagination import Batch, imaginable
from pal_mjlab.tasks.supermimic.mdp import tracking
from pal_mjlab.tasks.supermimic.mdp.tracking import BodyState

from .observations import reference

__all__ = [
  "tracked_bodies",
  "motion_global_root_pos_exp",
  "motion_global_root_ori_exp",
  "motion_body_pos_exp",
  "motion_body_ori_exp",
  "motion_body_lin_vel_exp",
  "motion_body_ang_vel_exp",
  "motion_root_lin_vel_b_exp",
  "motion_root_ang_vel_b_exp",
  "motion_joint_pos_exp",
  "motion_joint_vel_exp",
  "motion_joint_pos_l2",
]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def tracked_bodies(b: Batch) -> tuple[BodyState, BodyState]:
  """The robot's and the reference's command bodies (same order, anchor first), once per
  batch: the tracking rewards and the failure terminations share them."""
  if "wbc_bodies" not in b.memo:
    idx = b.command_model.body_index(b.spec)
    k = b.kin
    robot = BodyState(k.body_pos, k.body_quat, k.body_lin_vel, k.body_ang_vel)
    if idx is not None:
      robot = BodyState(*(t[:, idx] for t in robot))
    b.memo["wbc_bodies"] = (robot, reference(b).bodies)
  return b.memo["wbc_bodies"]


def _exp(error: torch.Tensor, std: float) -> torch.Tensor:
  return torch.exp(-error / std**2)


def _tracking(b: Batch, error_fn, std: float) -> torch.Tensor:
  robot, ref = tracked_bodies(b)
  return _exp(error_fn(robot, ref), std)


# Body tracking (mjlab's tracking rewards) -------------------------------------------


@imaginable
def motion_global_root_pos_exp(b: Batch, std: float) -> torch.Tensor:
  return _tracking(b, tracking.anchor_pos_error, std)


@imaginable
def motion_global_root_ori_exp(b: Batch, std: float) -> torch.Tensor:
  return _tracking(b, tracking.anchor_ori_error, std)


@imaginable
def motion_body_pos_exp(b: Batch, std: float) -> torch.Tensor:
  return _tracking(b, tracking.body_pos_error, std)


@imaginable
def motion_body_ori_exp(b: Batch, std: float) -> torch.Tensor:
  return _tracking(b, tracking.body_ori_error, std)


@imaginable
def motion_body_lin_vel_exp(b: Batch, std: float) -> torch.Tensor:
  return _tracking(b, tracking.body_lin_vel_error, std)


@imaginable
def motion_body_ang_vel_exp(b: Batch, std: float) -> torch.Tensor:
  return _tracking(b, tracking.body_ang_vel_error, std)


# Root velocity in the robot's base frame -------------------------------------------


def _root_vel_error_b(b: Batch, field: str) -> torch.Tensor:
  robot, ref = tracked_bodies(b)
  quat = robot.quat[:, 0]
  ref_b = quat_apply_inverse(quat, getattr(ref, field)[:, 0])
  robot_b = quat_apply_inverse(quat, getattr(robot, field)[:, 0])
  return (ref_b - robot_b).square().sum(-1)


@imaginable
def motion_root_lin_vel_b_exp(b: Batch, std: float) -> torch.Tensor:
  """Root linear velocity tracking in the robot's base frame."""
  return _exp(_root_vel_error_b(b, "lin_vel"), std)


@imaginable
def motion_root_ang_vel_b_exp(b: Batch, std: float) -> torch.Tensor:
  """Root angular velocity tracking in the robot's base frame."""
  return _exp(_root_vel_error_b(b, "ang_vel"), std)


# Joints ------------------------------------------------------------------------------


def _joints(b: Batch, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, list[int]]:
  """State columns of ``asset_cfg``'s joints and their robot joint ids (the reference's
  columns)."""
  idx = b.spec.joint_index(asset_cfg.joint_ids)
  ids = b.spec.cached(
    ("robot_joint_ids", str(asset_cfg.joint_ids)),
    lambda: torch.tensor(
      [b.spec.joint_ids[c] for c in b.spec.joint_cols(asset_cfg.joint_ids)],
      device=b.state.device,
    ),
  )
  return idx, ids


def _joint_stds(b: Batch, asset_cfg: SceneEntityCfg, std: float | dict[str, float]):
  """Each of ``asset_cfg``'s joints' std, in the state's order: one for all, or by joint
  name regex (every joint must match exactly one)."""
  if not isinstance(std, dict):
    return std

  def resolve() -> torch.Tensor:
    names = [b.spec.joint_names[c] for c in b.spec.joint_cols(asset_cfg.joint_ids)]
    _, matched, values = resolve_matching_names_values(data=std, list_of_strings=names)
    if len(matched) != len(names):
      missing = sorted(set(names) - set(matched))
      raise ValueError(f"No std for the joints {missing} (std: {std})")
    return torch.tensor(values, device=b.state.device)

  return b.spec.cached(("joint_stds", str(asset_cfg.joint_ids), str(std)), resolve)


def _joint_errors(b: Batch, std, asset_cfg: SceneEntityCfg, field: str) -> torch.Tensor:
  """Each joint's squared error over its std², ``(ref - q)² / std²``."""
  idx, ids = _joints(b, asset_cfg)
  if field == "pos":
    ref, actual = reference(b).joint_pos[:, ids], b.qpos[:, 7:][:, idx]
  else:
    ref, actual = reference(b).joint_vel[:, ids], b.qvel[:, 6:][:, idx]
  return (ref - actual).square() / _joint_stds(b, asset_cfg, std) ** 2


# The joint kernels are a mean of per-joint kernels, mean_j exp(-e_j² / std_j²), not one
# kernel of the summed error: that one is a product of the joints' kernels, so a joint far
# off scaled down every other joint's gradient, and it went flat at ~0.3 rad RMS. Per joint
# stds put the leg length joints (m) and the hinges (rad) on their own scales.


@imaginable
def motion_joint_pos_exp(
  b: Batch, std: float | dict[str, float], asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  return torch.exp(-_joint_errors(b, std, asset_cfg, "pos")).mean(-1)


@imaginable
def motion_joint_vel_exp(
  b: Batch, std: float | dict[str, float], asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  return torch.exp(-_joint_errors(b, std, asset_cfg, "vel")).mean(-1)


@imaginable
def motion_joint_pos_l2(
  b: Batch, std: float | dict[str, float], asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """``motion_joint_pos_exp``'s exponent, mean_j (e_j² / std_j²), as a penalty: its
  gradient grows with the error, where the kernel's has faded."""
  return _joint_errors(b, std, asset_cfg, "pos").mean(-1)
