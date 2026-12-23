"""The PAL Pro Gripper of the Kangaroo, with its impedance controller.

The gripper is the full model's, whose MJCF comes from pal_pro_gripper_description. The
controller is that of pal_pro_gripper_controller_configuration's
gripper_effort_controller.yaml, on the gap between the fingertips: 0 (closed) to 0.07 m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
from mjlab.actuator import ActuatorCmd, IdealPdActuator, IdealPdActuatorCfg
from mjlab.entity import Entity
from mjlab.sim import MujocoCfg
from pal_mjlab import PAL_MJLAB_SRC_PATH

KANGAROO_FULL_XML = (
  PAL_MJLAB_SRC_PATH / "robots" / "pal_kangaroo_full" / "xmls" / "kangaroo_full.xml"
)

GRIPPER_STROKE = 0.07
"""Metres between the open fingertips. The gripper's joint is this gap."""

# The linkage, as in pal_pro_gripper_transmissions, in metres. The description's URDF turns
# the fingers by 8.28 rad for every metre instead: 60 mm apart when open, 5 mm when closed.
_FINGER_LENGTH = 0.05
_GAP_UPRIGHT = 2 * (0.0288 - 0.014823 - 0.0115)
"""Between the fingertips when the fingers are upright."""


def _finger_turn(gap: float) -> float:
  """How far each finger leans outwards, in rad, when the fingertips are this far apart."""
  return math.asin((gap - _GAP_UPRIGHT) / (2 * _FINGER_LENGTH))


def gripper_joint_pos(gap: float) -> dict[str, float]:
  """All joints of both grippers when the fingertips are this far apart."""
  turn = _finger_turn(gap)
  return {
    "gripper_(left|right)_finger_joint": gap,
    "gripper_(left|right)_finger_right_joint": 0.22 * gap,
    "gripper_.*_(inner|outer)_finger_.*_joint": -turn,
    "gripper_.*_fingertip_.*_joint": turn,
  }


def _gap_of_turn() -> np.ndarray:
  """MuJoCo couples joints by a polynomial of degree 4. This one is right to 2 micrometres."""
  turns = np.linspace(_finger_turn(0.0), _finger_turn(GRIPPER_STROKE), 200)
  gaps = _GAP_UPRIGHT + 2 * _FINGER_LENGTH * np.sin(turns)
  return np.polynomial.polynomial.polyfit(turns, gaps, 4)


def grasping_solver_cfg() -> MujocoCfg:
  """MuJoCo's settings for scenes where the gripper holds something, at 5 ms steps.

  The friction cone and impratio are kangaroo_description's. With MuJoCo's own, what is
  held slides out by 1 to 2 mm every second. They need more than 10 iterations.
  """
  return MujocoCfg(timestep=0.005, iterations=20, cone="elliptic", impratio=100)


def attach_gripper(spec: mujoco.MjSpec, side: str) -> None:
  """Replace the welded gripper of the simple model with the full model's."""
  hand = spec.body(f"arm_{side}_7_link")
  for body in list(hand.bodies):
    if body.name.startswith("gripper_"):
      spec.delete(body)
  for geom in list(hand.geoms):
    if geom.meshname == "base_link_tc":
      spec.delete(geom)

  full = mujoco.MjSpec.from_file(str(KANGAROO_FULL_XML))
  gripper = f"gripper_{side}_"
  # Only the gripper: its meshes are already in the simple model, by the same names.
  base = full.body(f"{gripper}base_link")
  for geom in base.find_all("geom"):
    if geom.material:
      geom.rgba = full.material(geom.material).rgba
      geom.material = ""
  for elements in (
    full.meshes,
    full.materials,
    full.actuators,
    full.tendons,
    full.keys,
  ):
    for element in list(elements):
      full.delete(element)
  for equality in list(full.equalities):
    if not equality.name1.startswith(gripper):
      full.delete(equality)
  for exclude in list(full.excludes):
    if not exclude.bodyname1.startswith(gripper):
      full.delete(exclude)
  # The simple model's hand has the mass of the gripper's base in its own.
  bare = full.body(hand.name)
  hand.mass, hand.ipos = bare.mass, bare.ipos
  hand.inertia, hand.iquat = bare.inertia, bare.iquat

  full.option.timestep = spec.option.timestep
  full.option.integrator = spec.option.integrator
  tool = hand.add_frame(pos=full.body(f"arm_{side}_tool_link").pos)
  tool.attach_body(base, "", "")

  # The description's couplings are for steps of 0.5 ms: at the 5 ms of training they give
  # by millimetres. These are as stiff as the full model's leg loops. The armature is the
  # one the description's MuJoCo defaults give every joint.
  gap = _gap_of_turn()
  for equality in spec.equalities:
    if not equality.name1.startswith(gripper):
      continue
    equality.solimp[:3] = (0.99, 0.999, 0.001)
    if "fingertip" in equality.name2:
      equality.data[:5] = gap
    elif "inner" in equality.name2 or "outer" in equality.name2:
      equality.data[:5] = gap * (1, -1, 1, -1, 1)  # these turn the other way
  for joint in spec.joints:
    if joint.name.startswith(gripper):
      joint.armature = 0.01

  for exclude in list(spec.excludes):
    if exclude.bodyname1 == hand.name and "fingertip" in exclude.bodyname2:
      spec.delete(exclude)
  for finger in ("left", "right"):
    for link in ("fingertip", "inner_finger", "outer_finger"):
      name = f"{gripper}{link}_{finger}"
      spec.body(f"{name}_link").add_geom(
        name=f"{name}_collision",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=link,
        group=3,
        density=0.0,
      )
      spec.add_exclude(bodyname1=hand.name, bodyname2=f"{name}_link")


@dataclass(kw_only=True)
class GripperActuatorCfg(IdealPdActuatorCfg):
  """The gripper's PID. What closes the fingers is negative."""

  target_names_expr: tuple[str, ...] = ("gripper_.*_finger_joint",)
  stiffness: float = 1880.0
  damping: float = 254.0
  integral: float = 3000.0
  integral_limits: tuple[float, float] = (-40.0, 80.0)
  effort_limit: float = 130.0
  # The rotor through the linkage: 13 kg closed to 28 kg open, taken at mid stroke.
  armature: float | None = 15.0

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> GripperActuator:
    return GripperActuator(self, entity, target_ids, target_names)


class GripperActuator(IdealPdActuator[GripperActuatorCfg]):
  """A PD with an integral term, clamped on its own and not by the effort limit."""

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    super().edit_spec(spec, target_names)
    # The description's 10 N would cut the controller's force.
    limit = self.cfg.effort_limit
    for name in target_names:
      spec.joint(name).actfrcrange = (-limit, limit)

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self._gain_dt = self.cfg.integral * mj_model.opt.timestep
    self._integral = torch.zeros((data.nworld, len(self.target_names)), device=device)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    assert self.stiffness is not None and self.damping is not None
    assert self.force_limit is not None
    error = cmd.position_target - cmd.pos
    effort = self.stiffness * error + self.damping * (cmd.velocity_target - cmd.vel)
    effort += self._integral + cmd.effort_target
    if cmd.reset_env_ids is None:
      self._integral += self._gain_dt * error
      self._integral.clamp_(*self.cfg.integral_limits)
    return torch.clamp(effort, -self.force_limit, self.force_limit)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._integral[slice(None) if env_ids is None else env_ids] = 0.0

  def state(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """What the PID remembers. Without it, what is held slips until it has built up."""
    return {"integral": self._integral[env_ids]}

  def restore(self, env_ids: torch.Tensor, state: dict[str, torch.Tensor]) -> None:
    """For after a reset, which mjlab does before the reset events."""
    self._integral[env_ids] = state["integral"]
