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
  standing_command_name: str | None = None,
  arm_action_name: str | None = None,
  arm_offset_ranges: dict[str, tuple[float, float]] | None = None,
) -> None:
  """Sample a held box and split its mass equally between the payload bodies.

  With probability ``empty_prob`` no box is held (mass exactly 0), otherwise the
  box mass is uniform in ``mass_range``. Used at reset and as an interval event
  that models a pick-up / put-down.

  Args:
    asset_cfg: Entity and ``body_names`` of the payload point masses.
    mass_range: Total box mass range in kg.
    empty_prob: Probability of holding no box.
    standing_command_name: If set, only envs whose velocity command of this name
      is a standing command are changed (pick / place happens while standing).
      Leave unset at reset: commands are resampled after reset events run.
    arm_action_name: If set, the
      :class:`~pal_mjlab.tasks.velocity.mdp.HoldDefaultJointPosAction` of this
      name is retargeted to a new arm pose, so every pick / place moves the arms.
    arm_offset_ranges: Joint-name regex to offset range (rad) from the default
      joint position for the new arm pose; joints not matched go to default.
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

  if arm_action_name is not None:
    arm = env.action_manager.get_term(arm_action_name)
    target = entity.data.default_joint_pos[env_ids][:, arm.joint_ids].clone()
    names = [entity.joint_names[i] for i in arm.joint_ids.tolist()]
    for pattern, (low, high) in (arm_offset_ranges or {}).items():
      cols = [k for k, name in enumerate(names) if re.fullmatch(pattern, name)]
      if not cols:
        raise ValueError(f"'{pattern}' matches none of the arm joints {names}.")
      target[:, cols] += sample_uniform(low, high, (n, len(cols)), env.device)
    arm.set_target(env_ids, target)
