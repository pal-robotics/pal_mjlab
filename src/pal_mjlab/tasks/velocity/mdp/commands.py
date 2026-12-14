from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

from pal_mjlab.tasks.velocity.mdp.arm_poses import (
  ArmPoseLibraryCfg,
  build_arm_pose_library,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class DualBandVelocityCommand(UniformVelocityCommand):
  """Uniform velocity command with configurable low-velocity sampling bands."""

  cfg: DualBandVelocityCommandCfg  # type: ignore[assignment]

  def __init__(self, cfg: DualBandVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._minimum_magnitudes = (
      cfg.min_lin_vel_x,
      cfg.min_lin_vel_y,
      cfg.min_ang_vel_z,
    )
    self._command_ranges = (
      cfg.ranges.lin_vel_x,
      cfg.ranges.lin_vel_y,
      cfg.ranges.ang_vel_z,
    )

  @staticmethod
  def _sample_uniform_interval(
    values: torch.Tensor, interval: tuple[float, float]
  ) -> torch.Tensor:
    lower, upper = interval
    return lower + torch.rand_like(values) * (upper - lower)

  def _sample_inside_low_velocity_band(self, command: torch.Tensor) -> torch.Tensor:
    """Sample configured nonzero components inside their low-velocity band."""
    for axis, (minimum, (lower, upper)) in enumerate(
      zip(self._minimum_magnitudes, self._command_ranges, strict=True)
    ):
      if minimum == 0.0 or (lower == 0.0 and upper == 0.0):
        continue

      component = command[:, axis]
      nonzero = component != 0.0
      inside_band = (max(lower, -minimum), min(upper, minimum))
      component[nonzero] = self._sample_uniform_interval(
        component[nonzero], inside_band
      )

    return command

  def _sample_outside_low_velocity_band(self, command: torch.Tensor) -> torch.Tensor:
    """Sample configured nonzero components outside their low-velocity band."""
    for axis, (minimum, (lower, upper)) in enumerate(
      zip(self._minimum_magnitudes, self._command_ranges, strict=True)
    ):
      if minimum == 0.0 or (lower == 0.0 and upper == 0.0):
        continue

      component = command[:, axis]
      nonzero = component != 0.0

      below_band = None
      if lower < -minimum:
        below_band = (lower, min(upper, -minimum))

      above_band = None
      if upper > minimum:
        above_band = (max(lower, minimum), upper)

      if below_band is None:
        assert above_band is not None
        component[nonzero] = self._sample_uniform_interval(
          component[nonzero], above_band
        )
      elif above_band is None:
        component[nonzero] = self._sample_uniform_interval(
          component[nonzero], below_band
        )
      else:
        below_band_lower, below_band_upper = below_band
        above_band_lower, above_band_upper = above_band
        below_band_width = below_band_upper - below_band_lower
        above_band_width = above_band_upper - above_band_lower
        # Choose each interval by its width to keep the union uniformly sampled.
        probability_below_band = below_band_width / (
          below_band_width + above_band_width
        )

        choose_below_band = (
          torch.rand_like(component) < probability_below_band
        ) & nonzero
        choose_above_band = (~choose_below_band) & nonzero
        component[choose_below_band] = self._sample_uniform_interval(
          component[choose_below_band], below_band
        )
        component[choose_above_band] = self._sample_uniform_interval(
          component[choose_above_band], above_band
        )

    return command

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)

    straight_mask = (
      torch.rand(len(env_ids), device=self.device) < self.cfg.rel_straight_envs
    )
    straight_ids = env_ids[straight_mask]
    self.vel_command_b[straight_ids, 1:3] = 0.0
    self.is_heading_env[straight_ids] = False
    self.is_world_env[straight_ids] = False

    moving_ids = env_ids[~self.is_standing_env[env_ids]]
    inside_low_mask = (
      torch.rand(len(moving_ids), device=self.device) < self.cfg.rel_inside_low
    )
    inside_low_ids = moving_ids[inside_low_mask]
    outside_low_ids = moving_ids[~inside_low_mask]
    if len(inside_low_ids) > 0:
      self.vel_command_b[inside_low_ids] = self._sample_inside_low_velocity_band(
        self.vel_command_b[inside_low_ids]
      )
    if len(outside_low_ids) > 0:
      self.vel_command_b[outside_low_ids] = self._sample_outside_low_velocity_band(
        self.vel_command_b[outside_low_ids]
      )

    world_ids = moving_ids[self.is_world_env[moving_ids]]
    self.vel_command_w[world_ids] = self.vel_command_b[world_ids]


@dataclass(kw_only=True)
class DualBandVelocityCommandCfg(UniformVelocityCommandCfg):
  """Per-axis low-velocity sampling bands; zero remains a valid command."""

  rel_straight_envs: float = 0.0
  """Fraction of resampled commands constrained to signed x-only motion."""

  rel_inside_low: float = 0.0
  """Fraction of moving commands sampled inside every configured low-velocity band."""

  min_lin_vel_x: float = 0.0
  """Magnitude boundary of the x low-velocity band; zero disables the band."""

  min_lin_vel_y: float = 0.0
  """Magnitude boundary of the y low-velocity band; zero disables the band."""

  min_ang_vel_z: float = 0.0
  """Magnitude boundary of the yaw low-velocity band; zero disables the band."""

  def __post_init__(self) -> None:
    super().__post_init__()
    velocity_bands = {
      "min_lin_vel_x": (self.min_lin_vel_x, self.ranges.lin_vel_x),
      "min_lin_vel_y": (self.min_lin_vel_y, self.ranges.lin_vel_y),
      "min_ang_vel_z": (self.min_ang_vel_z, self.ranges.ang_vel_z),
    }
    if not 0.0 <= self.rel_inside_low <= 1.0:
      raise ValueError(
        f"rel_inside_low must be between 0 and 1; got {self.rel_inside_low}."
      )

    for name, (minimum, (lower, upper)) in velocity_bands.items():
      if minimum < 0.0:
        raise ValueError(f"{name} must be non-negative; got {minimum}.")
      if minimum == 0.0 or (lower == 0.0 and upper == 0.0):
        continue

      maximum_range_magnitude = max(abs(lower), abs(upper))
      if minimum > maximum_range_magnitude:
        raise ValueError(
          f"{name}={minimum} exceeds the maximum magnitude "
          f"{maximum_range_magnitude} available in range ({lower}, {upper})."
        )

      inside_band_lower = max(lower, -minimum)
      inside_band_upper = min(upper, minimum)
      has_inside_band = inside_band_lower < inside_band_upper
      has_below_band = lower < -minimum
      has_above_band = upper > minimum

      if self.rel_inside_low > 0.0 and not has_inside_band:
        raise ValueError(
          f"{name}={minimum} leaves no values inside the low-velocity band "
          f"for range ({lower}, {upper})."
        )
      if self.rel_inside_low < 1.0 and not (has_below_band or has_above_band):
        raise ValueError(
          f"{name}={minimum} leaves no values outside the low-velocity band "
          f"for range ({lower}, {upper})."
        )
    if self.init_velocity_prob != 0.0:
      raise ValueError(
        "DualBandVelocityCommandCfg post-processes commands after the parent "
        "initializes velocity; set init_velocity_prob=0.0."
      )
    if self.rel_forward_envs != 0.0:
      raise ValueError(
        "DualBandVelocityCommandCfg replaces rel_forward_envs with "
        "rel_straight_envs; set rel_forward_envs=0.0."
      )

  def build(self, env: ManagerBasedRlEnv) -> DualBandVelocityCommand:
    return DualBandVelocityCommand(self, env)


class SpeedCoupledVelocityCommand(UniformVelocityCommand):
  """Uniform velocity command whose lateral and yaw commands shrink at high speed.

  After the usual uniform sampling, ``lin_vel_y`` and ``ang_vel_z`` are multiplied
  by a per-env factor that goes linearly from 1 at ``|lin_vel_x| <= coupling_start``
  to ``min_scale`` at ``|lin_vel_x| >= coupling_end``. Heading envs recompute their
  yaw rate every step, so it is also clipped to the scaled ``ang_vel_z`` range.
  World-frame envs keep their world-frame lateral command (not rescaled per step).
  """

  cfg: SpeedCoupledVelocityCommandCfg  # type: ignore[assignment]

  def __init__(self, cfg: SpeedCoupledVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.lateral_yaw_scale = torch.ones(self.num_envs, device=self.device)

  def _coupling_scale(self, lin_vel_x: torch.Tensor) -> torch.Tensor:
    span = self.cfg.coupling_end - self.cfg.coupling_start
    t = ((lin_vel_x.abs() - self.cfg.coupling_start) / span).clamp(0.0, 1.0)
    return 1.0 - (1.0 - self.cfg.min_scale) * t

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    scale = self._coupling_scale(self.vel_command_b[env_ids, 0])
    self.lateral_yaw_scale[env_ids] = scale
    self.vel_command_b[env_ids, 1] *= scale
    self.vel_command_b[env_ids, 2] *= scale
    self.vel_command_w[env_ids, 1] *= scale
    self.vel_command_w[env_ids, 2] *= scale
    turn_p = self.cfg.rel_turn_in_place_envs
    back_p = self.cfg.rel_backward_envs
    if turn_p + back_p > 0.0:
      u = torch.rand(len(env_ids), device=self.device)
      turn_ids = env_ids[u < turn_p]
      back_ids = env_ids[(u >= turn_p) & (u < turn_p + back_p)]
      lo = self.cfg.ranges.lin_vel_x[0]
      min_speed = self.cfg.backward_min_speed
      if len(back_ids) > 0 and -lo > min_speed:
        # Straight backward (the counterpart of the forward-only envs).
        speed = torch.empty(len(back_ids), device=self.device).uniform_(min_speed, -lo)
        self.vel_command_b[back_ids, 0] = -speed
        self.vel_command_b[back_ids, 1:] = 0.0
        self.vel_command_w[back_ids] = self.vel_command_b[back_ids]
        self.lateral_yaw_scale[back_ids] = 1.0
        self.is_heading_env[back_ids] = False
        self.is_forward_env[back_ids] = False
        self.is_world_env[back_ids] = False
      if len(turn_ids) > 0:
        # Pure yaw-rate command (no heading control, which would decay it).
        yaw = self.vel_command_b[turn_ids, 2]
        min_rate = self.cfg.turn_in_place_min_rate
        self.vel_command_b[turn_ids, 2] = torch.where(
          yaw < 0.0, yaw.clamp(max=-min_rate), yaw.clamp(min=min_rate)
        )
        self.vel_command_b[turn_ids, :2] = 0.0
        self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]
        self.lateral_yaw_scale[turn_ids] = 1.0
        self.is_heading_env[turn_ids] = False
        self.is_forward_env[turn_ids] = False
        self.is_world_env[turn_ids] = False

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    super()._update_command(env_ids)
    if self.cfg.heading_command:
      heading_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
      scale = self.lateral_yaw_scale[heading_ids]
      lo, hi = self.cfg.ranges.ang_vel_z
      self.vel_command_b[heading_ids, 2] = torch.clamp(
        self.vel_command_b[heading_ids, 2], min=lo * scale, max=hi * scale
      )


@dataclass(kw_only=True)
class SpeedCoupledVelocityCommandCfg(UniformVelocityCommandCfg):
  """Velocity command with lateral/yaw ranges reduced at high forward speed."""

  coupling_start: float = 1.5
  """|lin_vel_x| (m/s) up to which lin_vel_y and ang_vel_z keep their full range."""

  coupling_end: float = 4.0
  """|lin_vel_x| (m/s) from which lin_vel_y and ang_vel_z are scaled by min_scale."""

  min_scale: float = 0.25
  """Scale applied to lin_vel_y and ang_vel_z at and above coupling_end."""

  rel_turn_in_place_envs: float = 0.0
  """Fraction of the resamples turned into turning on the spot: zero linear
  velocity, a yaw rate from ``ranges.ang_vel_z`` (at least
  ``turn_in_place_min_rate`` in magnitude), no heading control. With independent
  uniform sampling of x, y and yaw, |v| < 0.1 m/s with a real yaw command is only
  ~2 % of the samples. Standing envs still override it."""

  turn_in_place_min_rate: float = 0.2
  """Minimum |yaw rate| (rad/s) of the turn-in-place commands."""

  rel_backward_envs: float = 0.0
  """Fraction of the resamples turned into walking straight backward: lin_vel_x
  uniform in ``[ranges.lin_vel_x[0], -backward_min_speed]``, no lateral or yaw
  command, no heading control. The counterpart of ``rel_forward_envs``: without it
  a straight backward command (|y|, |yaw| < 0.1) is ~2 % of the backward samples,
  while straight forward gets ``rel_forward_envs``. Exclusive with the
  turn-in-place envs; standing envs still override it."""

  backward_min_speed: float = 0.1
  """Minimum backward speed (m/s) of the backward commands."""

  def __post_init__(self) -> None:
    super().__post_init__()
    if not 0.0 <= self.coupling_start < self.coupling_end:
      raise ValueError(
        "Expected 0 <= coupling_start < coupling_end; got "
        f"{self.coupling_start} and {self.coupling_end}."
      )
    if not 0.0 <= self.min_scale <= 1.0:
      raise ValueError(f"min_scale must be between 0 and 1; got {self.min_scale}.")
    for name in ("rel_turn_in_place_envs", "rel_backward_envs"):
      if not 0.0 <= getattr(self, name) <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1; got {getattr(self, name)}.")
    if self.rel_turn_in_place_envs + self.rel_backward_envs > 1.0:
      raise ValueError("rel_turn_in_place_envs + rel_backward_envs must be <= 1.")

  def build(self, env: ManagerBasedRlEnv) -> SpeedCoupledVelocityCommand:
    return SpeedCoupledVelocityCommand(self, env)


class ArmPoseCommand(CommandTerm):
  """Arm joint targets for walking while carrying an object.

  Each episode has a carrying mode, fixed for the whole episode:

  - ``free`` (0): any collision-free arm pose (including the default one).
  - ``box`` (1): both hands in front at box width (holding a box).
  - ``one_hand_left`` (2) / ``one_hand_right`` (3): one hand in front.

  The episode starts with the arms already at a pose of its mode (written to the
  simulation), and every ``resampling_time_range`` a new pose of the same mode is
  reached with a smooth (smoothstep) transition of ``transition_time_range``.
  Poses come from a library of collision-free poses built at start-up with
  forward kinematics (see ``arm_poses``).

  With probability ``static_episode_prob`` the pose never changes during the
  episode (as on the robot, where the arm command is the pose left by the
  teleoperation controller when switching to walking).

  The mode can be preset for the next episode with ``preset_episode_modes``
  (e.g. by a payload event, which runs before the command reset), otherwise it
  is sampled from ``mode_probs``.
  """

  MODES = ("free", "box", "one_hand_left", "one_hand_right")
  cfg: ArmPoseCommandCfg

  def __init__(self, cfg: ArmPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    names = cfg.library.left_joint_names + cfg.library.right_joint_names
    joint_ids, _ = self.robot.find_joints(names, preserve_order=True)
    self.joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self.joint_names = names

    lib = self._build_library(cfg)
    poses, sizes = [], []
    for mode in self.MODES:
      poses.append(torch.tensor(lib[mode], device=self.device, dtype=torch.float))
      sizes.append(len(lib[mode]))
    self._library = torch.cat(poses)
    self._sizes = torch.tensor(sizes, device=self.device)
    self._offsets = torch.cumsum(self._sizes, 0) - self._sizes
    self.mirror_signs = lib["mirror_signs"]

    n, j = self.num_envs, len(names)
    self._mode_probs = torch.tensor(
      [cfg.mode_probs[m] for m in self.MODES], device=self.device, dtype=torch.float
    )
    self.mode = torch.zeros(n, dtype=torch.long, device=self.device)
    self._preset = torch.zeros(n, dtype=torch.bool, device=self.device)
    self._start = torch.zeros(n, j, device=self.device)
    self._goal = torch.zeros(n, j, device=self.device)
    self._t = torch.zeros(n, device=self.device)
    self._duration = torch.ones(n, device=self.device)
    self._command = torch.zeros(n, j, device=self.device)
    self.metrics["arm_pose_error"] = torch.zeros(n, device=self.device)

  def _build_library(self, cfg: ArmPoseCommandCfg) -> dict[str, np.ndarray]:
    # Robot-only model (the spec has collision excludes against the terrain).
    spec = self.robot.spec.copy()
    for exclude in list(spec.excludes):
      if "terrain" in (exclude.bodyname1, exclude.bodyname2):
        spec.delete(exclude)
    model = spec.compile()
    default = self.robot.data.default_joint_pos[0].cpu().numpy()
    default_q = dict(zip(self.robot.joint_names, default.tolist(), strict=True))
    return build_arm_pose_library(model, cfg.library, default_q, seed=cfg.seed)

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def sample_modes(self, count: int) -> torch.Tensor:
    return torch.multinomial(self._mode_probs, count, replacement=True)

  def preset_episode_modes(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Sample the mode of the next episode of ``env_ids`` now and return it."""
    self.mode[env_ids] = self.sample_modes(len(env_ids))
    self._preset[env_ids] = True
    return self.mode[env_ids]

  def _sample_poses(self, modes: torch.Tensor) -> torch.Tensor:
    rand = torch.rand(len(modes), device=self.device)
    idx = self._offsets[modes] + (rand * self._sizes[modes]).long()
    return self._library[idx]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    starting = self.command_counter[env_ids] == 0
    new_ids = env_ids[starting & ~self._preset[env_ids]]
    if len(new_ids) > 0:
      self.mode[new_ids] = self.sample_modes(len(new_ids))
    self._preset[env_ids] = False

    goal = self._sample_poses(self.mode[env_ids])
    self._start[env_ids] = torch.where(starting[:, None], goal, self._command[env_ids])
    self._goal[env_ids] = goal
    self._t[env_ids] = 0.0
    duration = torch.empty(len(env_ids), device=self.device).uniform_(
      *self.cfg.transition_time_range
    )
    self._duration[env_ids] = torch.where(starting, 1e-6, duration)

    start_ids = env_ids[starting]
    if len(start_ids) > 0:
      static = (
        torch.rand(len(start_ids), device=self.device) < self.cfg.static_episode_prob
      )
      self.time_left[start_ids[static]] = float("inf")
      # The episode starts with the arms already at the commanded pose.
      self._command[start_ids] = goal[starting]
      self.robot.write_joint_position_to_sim(
        goal[starting], joint_ids=self.joint_ids, env_ids=start_ids
      )
      self.robot.write_joint_velocity_to_sim(
        torch.zeros_like(goal[starting]), joint_ids=self.joint_ids, env_ids=start_ids
      )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    if env_ids is None:
      self._t += self._env.step_dt
    alpha = torch.clamp(self._t[ids] / self._duration[ids], 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)  # Smoothstep.
    start, goal = self._start[ids], self._goal[ids]
    self._command[ids] = start + alpha[:, None] * (goal - start)

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self.joint_ids]
    error = torch.abs(q - self._command).mean(dim=1)
    self.metrics["arm_pose_error"] = error


def kangaroo_grippers_arm_pose_library() -> ArmPoseLibraryCfg:
  return ArmPoseLibraryCfg(
    left_joint_names=tuple(f"arm_left_{i}_joint" for i in range(1, 8)),
    right_joint_names=tuple(f"arm_right_{i}_joint" for i in range(1, 8)),
    left_grasp_bodies=(
      "gripper_left_fingertip_left_link",
      "gripper_left_fingertip_right_link",
    ),
    right_grasp_bodies=(
      "gripper_right_fingertip_left_link",
      "gripper_right_fingertip_right_link",
    ),
  )


def kangaroo_arm_pose_library() -> ArmPoseLibraryCfg:
  """Pose library of the 4-DoF arm model with the fake forearm (no gripper).

  The grasp point is the forearm tip (``arm_*_tip_link``): a box is held between
  both forearm tips, a small object at one tip.
  """
  return ArmPoseLibraryCfg(
    left_joint_names=tuple(f"arm_left_{i}_joint" for i in range(1, 5)),
    right_joint_names=tuple(f"arm_right_{i}_joint" for i in range(1, 5)),
    left_grasp_bodies=("arm_left_tip_link",),
    right_grasp_bodies=("arm_right_tip_link",),
    left_arm_body_prefixes=("arm_left_",),
    right_arm_body_prefixes=("arm_right_",),
  )


@dataclass(kw_only=True)
class ArmPoseCommandCfg(CommandTermCfg):
  """Configuration of :class:`ArmPoseCommand`."""

  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (4.0, 8.0)
  """Time between two arm poses of the episode."""
  transition_time_range: tuple[float, float] = (1.0, 2.5)
  """Duration of the smooth move from one pose to the next."""
  static_episode_prob: float = 0.0
  """Probability that the arm pose stays the same for the whole episode."""
  mode_probs: dict[str, float] = field(
    default_factory=lambda: {
      "free": 0.2,
      "box": 0.4,
      "one_hand_left": 0.2,
      "one_hand_right": 0.2,
    }
  )
  library: ArmPoseLibraryCfg = field(default_factory=kangaroo_grippers_arm_pose_library)
  seed: int = 0
  """Seed of the pose library (the same library for every run)."""

  def __post_init__(self) -> None:
    if not 0.0 <= self.static_episode_prob <= 1.0:
      raise ValueError("static_episode_prob must be in [0, 1].")
    if set(self.mode_probs) != set(ArmPoseCommand.MODES):
      raise ValueError(f"mode_probs must have the keys {ArmPoseCommand.MODES}.")
    if any(p < 0 for p in self.mode_probs.values()) or not sum(
      self.mode_probs.values()
    ):
      raise ValueError("mode_probs must be non-negative and not all zero.")

  def build(self, env: ManagerBasedRlEnv) -> ArmPoseCommand:
    return ArmPoseCommand(self, env)


class JointPoseCommand(CommandTerm):
  """Per-episode joint posture to hold (e.g. torso yaw/roll left by the WBC).

  At the start of each episode a target is sampled per joint, written to the
  simulation (the episode starts at that posture) and kept constant for the whole
  episode. Each joint is sampled from a normal distribution around its default
  position (``std``) clipped to ``+-limit``, so most targets are close to the
  default and the extremes are still visited. With the action of
  :class:`ArmCommandJointPositionActionCfg` (``extra_command_names``) a zero
  action holds the commanded posture.
  """

  cfg: JointPoseCommandCfg

  def __init__(self, cfg: JointPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    names = tuple(cfg.joints)
    joint_ids, _ = self.robot.find_joints(names, preserve_order=True)
    self.joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self.joint_names = names
    self._std = torch.tensor(
      [cfg.joints[n][0] for n in names], device=self.device, dtype=torch.float
    )
    self._limit = torch.tensor(
      [cfg.joints[n][1] for n in names], device=self.device, dtype=torch.float
    )
    self._default = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
    self._command = self._default.repeat(self.num_envs, 1)
    self.metrics["joint_pose_error"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    starting = self.command_counter[env_ids] == 0
    start_ids = env_ids[starting]
    if len(start_ids) == 0:
      return
    noise = torch.randn(len(start_ids), len(self.joint_names), device=self.device)
    offset = torch.clamp(noise * self._std, -self._limit, self._limit)
    target = self._default + offset
    self._command[start_ids] = target
    self.time_left[start_ids] = float("inf")
    self.robot.write_joint_position_to_sim(
      target, joint_ids=self.joint_ids, env_ids=start_ids
    )
    self.robot.write_joint_velocity_to_sim(
      torch.zeros_like(target), joint_ids=self.joint_ids, env_ids=start_ids
    )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    pass

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self.joint_ids]
    self.metrics["joint_pose_error"] = torch.abs(q - self._command).mean(dim=1)


@dataclass(kw_only=True)
class JointPoseCommandCfg(CommandTermCfg):
  """Configuration of :class:`JointPoseCommand`."""

  entity_name: str = "robot"
  joints: dict[str, tuple[float, float]] = field(
    default_factory=lambda: {
      # Torso yaw: std 15 deg, clipped at +-30 deg.
      "pelvis_2_joint": (math.radians(15.0), math.radians(30.0)),
      # Torso roll: kept near upright.
      "pelvis_1_joint": (0.03, 0.05),
    }
  )
  """Joint name -> (std, limit) of the target offset from the default position."""
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  """Unused: the posture is sampled once per episode."""

  def __post_init__(self) -> None:
    if any(std < 0 or lim < 0 for std, lim in self.joints.values()):
      raise ValueError("std and limit must be non-negative.")

  def build(self, env: ManagerBasedRlEnv) -> JointPoseCommand:
    return JointPoseCommand(self, env)
