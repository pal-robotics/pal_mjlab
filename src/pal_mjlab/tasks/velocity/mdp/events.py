"""Useful methods for custom MDP Events."""

import re

import torch
from mjlab.entity import Entity
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.envs.mdp.events import reset_root_state_uniform, resolve_env_ids
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def reset_root_state_terrain_yaw(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  terrain_yaw: dict[str, tuple[float, ...]],
  yaw_offset_range: tuple[float, float] = (0.0, 0.0),
  velocity_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Like ``reset_root_state_uniform``, but with a terrain-dependent yaw.

  Envs on the sub-terrains named in ``terrain_yaw`` (curriculum generator only)
  spawn facing one of the given base yaws (picked uniformly), with the yaw
  sampled uniformly from ``(yaw + yaw_offset_range[0], yaw + yaw_offset_range[1])``,
  e.g. facing a straight staircase. Every other env uses ``pose_range`` as is.
  """
  # Validate the names first, so a typo fails on the first reset (at env
  # creation) instead of being silently skipped below.
  terrain = env.scene.terrain
  generator = None if terrain is None else terrain.cfg.terrain_generator
  names = [] if generator is None else list(generator.sub_terrains)
  unknown = sorted(set(terrain_yaw) - set(names))
  if unknown:
    raise ValueError(
      f"Unknown sub-terrain(s) {unknown} in 'terrain_yaw'. Available: {names}."
    )

  env_ids = resolve_env_ids(env, env_ids)
  reset_root_state_uniform(env, env_ids, pose_range, velocity_range, asset_cfg)

  if terrain is None or generator is None:
    return
  if not generator.curriculum:
    return  # terrain_types only maps to sub-terrain columns in curriculum mode.

  terrain_types = terrain.terrain_types[env_ids]
  for name, yaws in terrain_yaw.items():
    ids = env_ids[terrain_types == names.index(name)]
    if len(ids) == 0:
      continue
    choice = torch.randint(len(yaws), (len(ids),), device=ids.device)
    for i, yaw in enumerate(yaws):
      sub_ids = ids[choice == i]
      if len(sub_ids) == 0:
        continue
      sub_pose_range = {
        **pose_range,
        "yaw": (yaw + yaw_offset_range[0], yaw + yaw_offset_range[1]),
      }
      reset_root_state_uniform(env, sub_ids, sub_pose_range, velocity_range, asset_cfg)


def reset_static_joints_by_offset(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  position_range: tuple[float, float],
  velocity_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  env_ids = resolve_env_ids(env, env_ids)

  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_vel is not None
  soft_joint_pos_limits = asset.data.soft_joint_pos_limits
  assert soft_joint_pos_limits is not None

  joint_pos = default_joint_pos[env_ids][:, asset_cfg.joint_ids].clone()
  joint_pos += sample_uniform(*position_range, joint_pos.shape, env.device)
  joint_pos_limits = soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
  joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

  joint_vel = default_joint_vel[env_ids][:, asset_cfg.joint_ids].clone()
  joint_vel += sample_uniform(*velocity_range, joint_vel.shape, env.device)

  joint_ids = asset_cfg.joint_ids
  if isinstance(joint_ids, list):
    joint_ids = torch.tensor(joint_ids, device=env.device)

  asset.write_joint_state_to_sim(
    joint_pos.view(len(env_ids), -1),
    joint_vel.view(len(env_ids), -1),
    env_ids=env_ids,
    joint_ids=joint_ids,
  )
  asset.set_joint_position_target(
    joint_pos,
    env_ids=env_ids,
    joint_ids=joint_ids,
  )


@requires_model_fields("body_mass", recompute=RecomputeLevel.set_const)
def randomize_payload(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  mass_range: tuple[float, float],
  empty_prob: float,
  arm_action_name: str,
  arm_ranges: dict[str, dict[str, tuple[float, float]]],
  box_arm_pose: str,
  empty_arm_pose_probs: dict[str, float],
  standing_command_name: str | None = None,
) -> None:
  """Sample a held box, split its mass between the payload bodies, and pose the arms.

  With probability ``empty_prob`` no box is held (mass exactly 0), otherwise the
  box mass is uniform in ``mass_range``. The arm pose follows from it: with a box
  the arms go to ``box_arm_pose``, without one to a pose drawn from
  ``empty_arm_pose_probs``. Used at reset and as an interval event that models a
  pick-up / put-down.

  In the interval event the mass changes when the arm motion starts, so the arms
  carry the box while still moving to their pose.

  Args:
    asset_cfg: Entity and ``body_names`` of the payload point masses.
    mass_range: Total box mass range in kg.
    empty_prob: Probability of holding no box.
    arm_action_name: The :class:`~pal_mjlab.tasks.velocity.mdp.HoldDefaultJointPosAction`
      that holds the arms.
    arm_ranges: Per named arm pose, joint-name regex to the range (rad) of absolute
      joint positions it is sampled from; joints not matched go to default.
    box_arm_pose: Name of the pose in ``arm_ranges`` used while holding a box.
    empty_arm_pose_probs: Relative probability of each pose while holding no box.
    standing_command_name: If set, only envs whose velocity command of this name
      is a standing command are changed, and their arms move to the new pose at the
      speed of the arm action. Leave unset at reset (commands are resampled after
      reset events run): the arms are then placed in the new pose directly.

  Raises:
    ValueError: If a pattern in ``arm_ranges`` matches no arm joint.
  """
  env_ids = resolve_env_ids(env, env_ids)
  if standing_command_name is not None:
    standing = env.command_manager.get_term(standing_command_name).is_standing_env
    env_ids = env_ids[standing[env_ids]]
  if len(env_ids) == 0:
    return

  entity: Entity = env.scene[asset_cfg.name]
  body_ids = entity.indexing.body_ids[asset_cfg.body_ids]
  n = len(env_ids)
  total = sample_uniform(*mass_range, (n,), env.device)
  total[torch.rand(n, device=env.device) < empty_prob] = 0.0
  env.sim.model.body_mass[env_ids[:, None], body_ids] = (
    total[:, None] / len(body_ids)
  ).expand(-1, len(body_ids))

  arm = env.action_manager.get_term(arm_action_name)
  arm_names = [entity.joint_names[i] for i in arm.joint_ids.tolist()]
  probs = torch.tensor(list(empty_arm_pose_probs.values()), device=env.device)
  empty_pose = torch.multinomial(probs, n, replacement=True)
  arm_pos = entity.data.default_joint_pos[env_ids][:, arm.joint_ids].clone()
  for pose, ranges in arm_ranges.items():
    in_pose = (total > 0.0) & (pose == box_arm_pose)
    if pose in empty_arm_pose_probs:
      index = list(empty_arm_pose_probs).index(pose)
      in_pose |= (total == 0.0) & (empty_pose == index)
    for pattern, (low, high) in ranges.items():
      cols = [k for k, name in enumerate(arm_names) if re.fullmatch(pattern, name)]
      if not cols:
        raise ValueError(f"'{pattern}' matches none of the arm joints {arm_names}.")
      sample = sample_uniform(low, high, (n, len(cols)), env.device)
      arm_pos[:, cols] = torch.where(in_pose[:, None], sample, arm_pos[:, cols])

  if standing_command_name is not None:
    arm.set_target(env_ids, arm_pos)
  else:
    # The arm action latches this pose when it is reset after the reset events.
    entity.write_joint_state_to_sim(
      arm_pos, torch.zeros_like(arm_pos), env_ids=env_ids, joint_ids=arm.joint_ids
    )
