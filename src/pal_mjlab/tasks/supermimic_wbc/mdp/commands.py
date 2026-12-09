"""The WBC motion command, made imaginable for SuperMimic.

``WbcMotionCommand`` is the WBC task's ``OnlineMotionCommand`` (CSV clips retargeted on
the fly, the adaptive failure sampler, the stand-still envs) with three changes:

- a clip's end ends the episode (``at_clip_end``, the ``motion_end`` termination) instead
  of teleporting the robot to a new clip mid-episode: imagination cannot foresee a
  teleport, and every stored transition must be physical;
- it provides its tensor twin, ``WbcCommandModel`` (``command_model()``), which moves the
  command state on tensors as the env does and gives the reference at any command state;
- it checkpoints its sampler's failure statistics (``state_dict``) and adds the WBC
  export metadata (``export_metadata``).

The command state is ``c = {"clip", "frame", "moving", "held"}`` (integer tensors): the
clip, the target frame (global index into the library), whether the env follows the clip
(1; 0: it holds the clip's first frame, a stand-still command), and the steps held so far.

The reference at a command state comes from the library's root and joint trajectories
(the CSV data) through ``TorchKinematics`` on the scene's model: plain tensor code, so the
imagination step stays compilable. Its CoP-vs-CoM distance, which needs every body's mass,
is computed once per library frame at start-up, with the same FK in large chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from pal_mjlab.rl.supermimic.command_model import CommandState
from pal_mjlab.rl.supermimic.names import imagination_cfg
from pal_mjlab.tasks.supermimic.mdp.tracking import (
  BodyState,
  projected_gravity_z,
  root_pose_error,
)
from pal_mjlab.tasks.WBC.mdp.commands import OnlineMotionCommand, OnlineMotionCommandCfg
from pal_mjlab.tasks.WBC.mdp.export_metadata import reference_joint_names
from pal_mjlab.utils.math.kinematics import TorchKinematics

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from pal_mjlab.rl.supermimic.imagination import BatchSpec

__all__ = ["WbcCommandModel", "WbcMotionCommand", "WbcMotionCommandCfg", "WbcReference"]


class WbcReference(NamedTuple):
  """The reference at a command state, (B, ...) each, in the env-local frame. Velocities
  are zero for the envs that hold their pose."""

  root_pos: torch.Tensor
  """(B, 3) root (anchor) position."""
  root_quat: torch.Tensor
  """(B, 4) root orientation, wxyz."""
  root_lin_vel_b: torch.Tensor
  """(B, 3) root linear velocity in the root frame."""
  root_ang_vel_b: torch.Tensor
  """(B, 3) root angular velocity in the root frame."""
  joint_pos: torch.Tensor
  """(B, nj) every robot joint, in the robot's joint order."""
  joint_vel: torch.Tensor
  cop_vs_com: torch.Tensor
  """(B, 1) planar distance between the whole-body CoM and the feet's midpoint."""
  bodies: BodyState
  """The command's ``body_names``, world-frame poses and velocities; body 0 is the anchor."""


class WbcCommandModel:
  """``WbcMotionCommand``'s tensor twin (``rl/supermimic/command_model.py``)."""

  def __init__(self, cmd: WbcMotionCommand) -> None:
    self.cmd = cmd
    self.max_held = cmd.cfg.max_timesteps_fixed
    self.time_left_cap = cmd.cfg.time_left_cap_s / cmd._env.step_dt
    self._body_index: tuple[object, torch.Tensor | None] | None = None

  # Simulator side ---------------------------------------------------------------

  def state(self) -> CommandState:
    cmd = self.cmd
    return {
      "clip": cmd.rand_motion.clone(),
      "frame": cmd.time_steps.clone(),
      "moving": cmd.moving_envs.long(),
      "held": cmd.fixed_time_steps.clone(),
    }

  # Imagination side -------------------------------------------------------------

  def last_frame(self, c: CommandState) -> torch.Tensor:
    return self.cmd.motion.segment_end_idx[c["clip"]] - 1

  def advance(self, c: CommandState) -> CommandState:
    frame = torch.minimum(c["frame"] + c["moving"], self.last_frame(c))
    return {**c, "frame": frame, "held": c["held"] + 1}

  def done(self, c: CommandState) -> torch.Tensor:
    """The step that targets the clip's last frame ends the episode; so does holding a
    pose for ``max_timesteps_fixed`` steps."""
    return torch.where(
      c["moving"].bool(), c["frame"] >= self.last_frame(c), c["held"] >= self.max_held
    )

  def termination_ref(self, c: CommandState) -> torch.Tensor:
    pos, quat = self.cmd.root_at(c["frame"])
    return torch.stack([pos[:, 2], projected_gravity_z(quat)], dim=-1)

  def root_pose_error(self, c: CommandState, qpos: torch.Tensor) -> torch.Tensor:
    """(B, 4) the reference root position in the robot's heading frame, and the yaw error
    (a privileged critic input)."""
    pos, quat = self.cmd.root_at(c["frame"])
    return root_pose_error(qpos[:, :3], qpos[:, 3:7], pos, quat)

  def time_left(self, c: CommandState) -> torch.Tensor:
    """(B, 1) steps left before ``done``, in [0, 1] over ``time_left_cap_s``."""
    left = torch.where(
      c["moving"].bool(), self.last_frame(c) - c["frame"], self.max_held - c["held"]
    ).float()
    return (left.clamp(0.0, self.time_left_cap) / self.time_left_cap)[:, None]

  # The reference ------------------------------------------------------------------

  def body_index(self, spec: BatchSpec) -> torch.Tensor | None:
    """Indices of the command's bodies (``reference``'s order) in a batch's FK bodies;
    None when they are exactly those bodies, in order. (The SuperMimic tracking rewards
    read the robot's bodies with it.)"""
    if self._body_index is None or self._body_index[0] is not spec:
      idx = [spec.body(name) for name in self.cmd.cfg.body_names]
      same = idx == list(range(len(spec.body_names)))
      tensor = None if same else torch.tensor(idx, device=self.cmd.device)
      self._body_index = (spec, tensor)
    return self._body_index[1]

  @torch.no_grad()
  def reference(self, c: CommandState) -> WbcReference:
    """The reference at the command state's target frames (terms share it through
    ``Batch.memo``: see ``observations.reference``)."""
    return self.cmd.reference_at(c["frame"], c["moving"])


class WbcMotionCommand(OnlineMotionCommand):
  cfg: WbcMotionCommandCfg

  def __init__(self, cfg: WbcMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if self.cfg.body_names[0] != self.cfg.anchor_body_name:
      raise ValueError("The anchor must be the first of body_names.")
    root = self.robot.body_names[0]
    if self.cfg.anchor_body_name != root:
      raise ValueError(
        f"The anchor must be the robot's root body ({root}): the reference's root "
        "trajectory is the anchor's."
      )
    prefix = f"{cfg.entity_name}/"
    self.fk = TorchKinematics(
      env.sim.mj_model,
      [prefix + name for name in cfg.body_names],
      joint_names=[prefix + name for name in self.robot.joint_names],
      device=self.device,
    )
    self.cop_vs_com = self._compute_cop_vs_com()
    self._command_model: WbcCommandModel | None = None

  # The reference ------------------------------------------------------------------

  def root_at(self, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 3) root position and (B, 4) wxyz orientation at library frames ``frame``."""
    lib = self.motion.source.motion_csv
    quat = lib.root_quat[frame].float()[:, [3, 0, 1, 2]]  # xyzw -> wxyz
    return lib.root_pos[frame].float(), quat / quat.norm(dim=-1, keepdim=True)

  def reference_at(self, frame: torch.Tensor, moving: torch.Tensor) -> WbcReference:
    """The reference at library frames ``frame``; zero velocities where not ``moving``."""
    lib = self.motion.source.motion_csv
    root_pos, root_quat = self.root_at(frame)
    lin_vel_w = lib.root_lin_vel[frame].float()
    ang_vel_w = lib.root_ang_vel[frame].float()
    joint_pos = lib.joint_pos[frame].float()
    joint_vel = lib.joint_vel[frame].float()
    ang_vel_b = quat_apply_inverse(root_quat, ang_vel_w)

    scale = moving.float()[:, None]
    qpos = torch.cat([root_pos, root_quat, joint_pos], dim=-1)
    qvel = torch.cat([lin_vel_w, ang_vel_b, joint_vel], dim=-1) * scale
    kin = self.fk.forward(qpos, qvel)
    ref = WbcReference(
      root_pos=root_pos,
      root_quat=root_quat,
      root_lin_vel_b=quat_apply_inverse(root_quat, lin_vel_w) * scale,
      root_ang_vel_b=ang_vel_b * scale,
      joint_pos=joint_pos,
      joint_vel=joint_vel * scale,
      cop_vs_com=self.cop_vs_com[frame],
      bodies=BodyState(kin.body_pos, kin.body_quat, kin.body_lin_vel, kin.body_ang_vel),
    )
    return ref

  @torch.no_grad()
  def _compute_cop_vs_com(self) -> torch.Tensor:
    """(N, 1) the WBC task's ``ref_CoP_vs_CoM`` at every library frame: the planar
    distance from the whole-body CoM to the midpoint of ``cop_body_names``.

    The CoM is every robot body's centre of mass weighted by its mass (the model's, before
    randomization), as the WBC pipeline's subtree CoM, from FK in large chunks: the cost
    does not depend on the number of envs (play runs with one)."""
    names = self.cfg.cop_body_names
    if not names:
      raise ValueError("cop_body_names: set the feet bodies (per robot).")
    model = self._env.sim.mj_model
    ids = [int(i) for i in self.robot.indexing.body_ids]
    bodies = [model.body(i).name for i in ids]
    prefix = f"{self.cfg.entity_name}/"
    missing = [n for n in names if prefix + n not in bodies]
    if missing:
      raise ValueError(f"cop_body_names {missing} are not bodies of the robot.")
    feet = [bodies.index(prefix + n) for n in names]
    fk = TorchKinematics(
      model, bodies, joint_names=[prefix + n for n in self.robot.joint_names],
      device=self.device,
    )
    mass = torch.tensor(model.body_mass[ids], dtype=torch.float32, device=self.device)
    ipos = torch.tensor(model.body_ipos[ids], dtype=torch.float32, device=self.device)
    weight = (mass / mass.sum())[None, :, None]
    lib = self.motion.source.motion_csv
    total = lib.joint_pos.shape[0]
    chunk = 1 << 16
    out = torch.empty(total, 1, device=self.device)
    for start in range(0, total, chunk):
      frames = torch.arange(start, min(start + chunk, total), device=self.device)
      root_pos, root_quat = self.root_at(frames)
      qpos = torch.cat([root_pos, root_quat, lib.joint_pos[frames].float()], dim=-1)
      kin = fk.forward(qpos, torch.zeros(len(frames), qpos.shape[1] - 1, device=self.device))
      com_bodies = kin.body_pos + quat_apply(kin.body_quat, ipos.expand_as(kin.body_pos))
      com = (com_bodies * weight).sum(dim=1)
      cop = kin.body_pos[:, feet, :2].mean(dim=1)
      out[frames] = torch.norm(com[:, :2] - cop, dim=-1, keepdim=True)
    return out

  # Episodes end at the clip's end ---------------------------------------------------

  @property
  def at_clip_end(self) -> torch.Tensor:
    """The step that just ran ends the episode (``WbcCommandModel.done``)."""
    return self.command_model().done(self.command_model().state())

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    """``MotionCommand._update_command`` without the wraparound: the frame stops at the
    clip's last one (``at_clip_end`` ends the episode) and a held pose is never resampled
    mid-episode."""
    model = self.command_model()
    ids = slice(None) if env_ids is None else env_ids
    c = {k: v[ids] for k, v in model.state().items()}
    nxt = model.advance(c)
    self.time_steps[ids] = nxt["frame"]
    self.fixed_time_steps[ids] = nxt["held"]

    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()
    self.update_relative_body_poses()

    # Fold failure counts into the EMA only on the per-step update (as the WBC command).
    if env_ids is None and self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()

  # SuperMimic ---------------------------------------------------------------------

  def command_model(self) -> WbcCommandModel:
    """This command's tensor twin, for SuperMimic's imagination (one per command)."""
    if self._command_model is None:
      self._command_model = WbcCommandModel(self)
    return self._command_model

  def export_metadata(self) -> dict:
    """The WBC metadata of the exported policy (as the WBC runner's)."""
    return {
      "anchor_body_name": self.cfg.anchor_body_name,
      "body_names": list(self.cfg.body_names),
      "reference_body_names": list(self.cfg.tracked_body_names or self.cfg.body_names),
      "reference_joint_names": reference_joint_names(
        self._env, imagination_cfg(self._env).actor_groups
      ),
    }

  # Checkpointing (``pal_mjlab/rl/command_state.py``) -----------------------------

  def state_dict(self) -> dict:
    """What the command learns across episodes: the adaptive sampler's failure EMA."""
    return {"bin_failed_count": self.bin_failed_count}

  def load_state_dict(self, state: dict) -> None:
    self.bin_failed_count.copy_(state["bin_failed_count"])


@dataclass(kw_only=True)
class WbcMotionCommandCfg(OnlineMotionCommandCfg):
  cop_body_names: tuple[str, ...] = ()
  """Bodies whose planar midpoint is the CoP of ``ref_cop_vs_com`` (the feet); set per
  robot, among ``body_names``."""

  time_left_cap_s: float = 3.0
  """Horizon of the critic's ``time_left`` input."""

  def build(self, env: ManagerBasedRlEnv) -> WbcMotionCommand:
    return WbcMotionCommand(self, env)
