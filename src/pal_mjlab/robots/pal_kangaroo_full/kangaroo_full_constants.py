"""PAL Kangaroo full-model constants: the legs with their bars, cranks and ball
screws, closed in loops by equality constraints, with 7-DoF arms and grippers.

Twelve screws (``leg_*_actuator``) move the legs; there are no ``leg_*_joint`` hip
or leg length joints as in the simple model (``pal_kangaroo``). Two actuators
(``pelvis_*_actuator``) move the two joints of the waist together, through a
differential: each is a tendon of the MJCF, which carries its rotor and its friction.

The MJCF is the one ``kangaroo_simulation`` generated, with the waist of a later one
that models its differential; ``get_kangaroo_full_spec`` changes on load what mjlab
needs different.
"""

import math
import re
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from pal_mjlab import PAL_MJLAB_SRC_PATH
from pal_mjlab.robots.pal_kangaroo.kangaroo_constants import get_kangaroo_spec
from pal_mjlab.robots.pal_kangaroo_full.kangaroo_full_entity import (
  ARM_DOF,
  SIMPLE_ACTUATORS,
  KangarooFullEntityCfg,
)

##
# MJCF and assets.
##

KANGAROO_FULL_XML: Path = (
  PAL_MJLAB_SRC_PATH / "robots" / "pal_kangaroo_full" / "xmls" / "kangaroo_full.xml"
)
assert KANGAROO_FULL_XML.exists()

_IMU_SITE = "torso_imu_link"
# The sensors of the simple model, by the names the tasks read. The site is where
# the simple model has its ``imu`` site.
_SENSORS = (
  ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO, mujoco.mjtObj.mjOBJ_SITE, _IMU_SITE),
  (
    "imu_lin_vel",
    mujoco.mjtSensor.mjSENS_VELOCIMETER,
    mujoco.mjtObj.mjOBJ_SITE,
    _IMU_SITE,
  ),
  (
    "imu_lin_acc",
    mujoco.mjtSensor.mjSENS_ACCELEROMETER,
    mujoco.mjtObj.mjOBJ_SITE,
    _IMU_SITE,
  ),
  (
    "root_angmom",
    mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    mujoco.mjtObj.mjOBJ_BODY,
    "base_link",
  ),
  ("imu_quat", mujoco.mjtSensor.mjSENS_FRAMEQUAT, mujoco.mjtObj.mjOBJ_SITE, _IMU_SITE),
)


def _add_collision(body: mujoco.MjsBody, name: str, **shape: Any) -> None:
  body.add_geom(
    name=name, group=3, contype=1, conaffinity=1, condim=1, density=0.0, **shape
  )


def _add_arm_collisions(spec: mujoco.MjSpec) -> None:
  """Add the arm and gripper collision geoms of the simple grippers model, which
  the MJCF lacks: same bodies, names, shapes and contact exclusions."""
  capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
  for side in ("left", "right"):
    _add_collision(
      spec.body(f"arm_{side}_4_link"),
      f"arm_{side}_4_collision",
      type=capsule,
      size=[0.07, 0.0, 0.0],
      fromto=[-0.325, 0.0, -0.025, 0.0, 0.0, -0.05],
      material="bright_orange",
    )
    _add_collision(
      spec.body(f"arm_{side}_7_link"),
      f"arm_{side}_7_collision",
      type=capsule,
      size=[0.05, 0.0, 0.0],
      fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.05],
      material="bright_orange",
    )
    spec.add_exclude(bodyname1=f"arm_{side}_4_link", bodyname2=f"arm_{side}_7_link")
    for finger in ("left", "right"):
      tip = f"gripper_{side}_fingertip_{finger}_link"
      _add_collision(
        spec.body(tip),
        f"{side}_fingertip_{finger}_collision",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="fingertip",
      )
      _add_collision(
        spec.body(f"gripper_{side}_inner_finger_{finger}_link"),
        f"gripper_{side}_inner_finger_{finger}_collision",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="inner_finger",
      )
      spec.add_exclude(bodyname1=f"arm_{side}_7_link", bodyname2=tip)


def _in_frame(quat: np.ndarray, vector: Any) -> np.ndarray:
  """``vector`` turned by ``quat``."""
  out = np.zeros(3)
  mujoco.mju_rotVecQuat(out, np.asarray(vector, dtype=float), quat)
  return out


def _use_4dof_arms(spec: mujoco.MjSpec) -> None:
  """Give the full model the arms of the 4-DoF robot: no wrists or grippers, and
  the forearm of the simple 4-DoF model, with its inertia, its tip link, its
  collision geom and its mesh, which takes the place of the 7-DoF forearm's. The
  forearm's frame is not the same in the two models: what is the simple model's
  goes through the turn between them."""
  wrist = re.compile(r"gripper_|arm_(left|right)_(5|6|7|tool)")
  for equality in list(spec.equalities):
    if wrist.search(equality.name1 or "") or wrist.search(equality.name2 or ""):
      spec.delete(equality)
  for exclude in list(spec.excludes):
    if wrist.search(exclude.bodyname1) or wrist.search(exclude.bodyname2):
      spec.delete(exclude)
  simple = get_kangaroo_spec()
  mesh_dir = Path(simple.modelfiledir) / simple.meshdir
  for side in ("left", "right"):
    forearm = spec.body(f"arm_{side}_4_link")
    for child in list(forearm.bodies):
      spec.delete(child)
    theirs = simple.body(f"arm_{side}_4_link")
    # The simple model's forearm frame in ours: both hang from the same upper arm.
    ours_inverse, turn = np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(ours_inverse, np.asarray(forearm.quat, dtype=float))
    mujoco.mju_mulQuat(turn, ours_inverse, np.asarray(theirs.quat, dtype=float))

    def turned(quat: Any, turn: np.ndarray = turn) -> np.ndarray:
      out = np.zeros(4)
      mujoco.mju_mulQuat(out, turn, np.asarray(quat, dtype=float))
      return out

    forearm.explicitinertial = True
    forearm.mass = theirs.mass
    forearm.ipos = _in_frame(turn, theirs.ipos)
    forearm.iquat = turned(theirs.iquat)
    forearm.inertia = theirs.inertia
    tip = simple.body(f"arm_{side}_tip_link")
    forearm.add_body(
      name=tip.name,
      pos=_in_frame(turn, tip.pos).tolist(),
      quat=turned(tip.quat).tolist(),
      explicitinertial=True,
      mass=tip.mass,
      ipos=list(tip.ipos),
      iquat=list(tip.iquat),
      inertia=list(tip.inertia),
    )
    # The mesh: a visual geom, of no mass and no contacts, in place of the 7-DoF one.
    for geom in list(forearm.geoms):
      if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.contype == 0:
        spec.delete(geom)
    (visual,) = [g for g in theirs.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]
    mesh = simple.mesh(visual.meshname)
    if spec.mesh(mesh.name) is None:
      spec.add_mesh(name=mesh.name, file=str(mesh_dir / mesh.file), scale=mesh.scale)
    forearm.add_geom(
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=mesh.name,
      pos=_in_frame(turn, visual.pos).tolist(),
      quat=turned(visual.quat).tolist(),
      contype=0,
      conaffinity=0,
      group=visual.group,
      density=0.0,
      rgba=list(simple.material(visual.material).rgba),
    )
    (collision,) = [g for g in theirs.geoms if g.name.endswith("_collision")]
    _add_collision(
      forearm,
      collision.name,
      type=collision.type,
      size=list(collision.size),
      pos=_in_frame(turn, collision.pos).tolist(),
      quat=turned(collision.quat).tolist(),
      material="bright_orange",
    )


def get_kangaroo_full_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(KANGAROO_FULL_XML))
  # mjlab adds its own actuators and its own initial keyframe.
  for element in (*spec.actuators, *spec.keys, *spec.sensors):
    spec.delete(element)
  for name, sensor_type, objtype, objname in _SENSORS:
    spec.add_sensor(name=name, type=sensor_type, objtype=objtype, objname=objname)
  if ARM_DOF == 4:
    _use_4dof_arms(spec)
  else:
    _add_arm_collisions(spec)
  return spec


def _joint_names() -> set[str]:
  """The joints the model has: with 4-DoF arms, not all those of the MJCF."""
  spec = get_kangaroo_full_spec()  # held, or MuJoCo frees it while its joints are read
  return {joint.name for joint in spec.joints}


##
# Actuator config.
##

# Stiffness and damping put each drive's armature at this natural frequency and
# damping ratio.
NATURAL_FREQ_HZ = 5.0
DAMPING_RATIO = 2.0


def _frequency(joint: str, frequencies: tuple[tuple[str, float], ...]) -> float | None:
  """The frequency of the first entry of ``frequencies`` that matches ``joint``."""
  return next((freq for expr, freq in frequencies if re.fullmatch(expr, joint)), None)


# Drives with another natural frequency [Hz] than NATURAL_FREQ_HZ, by a regular
# expression of the joints or tendons they are on, as in
# ``(("leg_.*_length_actuator", 10.0), ("leg_.*", 7.0))``: the first that matches.
NATURAL_FREQ_HZ_OF: tuple[tuple[str, float], ...] = ()
# Joints whose action scale is that of the stiffness of another natural frequency
# [Hz] than their drive's. The arms and the waist take that of softer gains than
# their own.
ACTION_SCALE_FREQ_HZ_OF: tuple[tuple[str, float], ...] = ((r"(arm|pelvis)_.*", 1.5),)

# A command reaches its actuator between COMMAND_DELAY_MIN_LAG and
# COMMAND_DELAY_MAX_LAG physics steps late, the same lag for every actuator of a
# robot, drawn again every COMMAND_DELAY_UPDATE_PERIOD steps. A greatest lag of 0
# is no delay.
COMMAND_DELAY_MIN_LAG = 0
COMMAND_DELAY_MAX_LAG = 0
COMMAND_DELAY_UPDATE_PERIOD = 200


def _natural_freq_hz(joint: str) -> float:
  """Natural frequency of the drive of ``joint``."""
  freq = _frequency(joint, NATURAL_FREQ_HZ_OF)
  return NATURAL_FREQ_HZ if freq is None else freq


def _waist_transmission() -> dict[str, dict[str, float]]:
  """The joints each actuator of the waist moves, with how far it turns for each:
  the tendons of the MJCF."""
  spec = mujoco.MjSpec.from_file(str(KANGAROO_FULL_XML))
  return {
    tendon.name: {wrap.target.name: float(wrap.coef) for wrap in tendon.path}
    for tendon in spec.tendons
  }


# The differential of the waist: an actuator's position is the sum of its joints'
# positions times these, as ros2_control's DifferentialTransmission gives it on the
# robot.
KANGAROO_FULL_WAIST_TRANSMISSION = _waist_transmission()


def _actuator(
  targets: list[str],
  armature: float,
  effort_limit: float,
  override: bool = False,
  transmission_type: TransmissionType = TransmissionType.JOINT,
) -> BuiltinPositionActuatorCfg:
  """Gains for ``armature``, which replaces the MJCF's with ``override``.

  ``targets``, joints or tendons, share a natural frequency.
  """
  natural_freq = _natural_freq_hz(targets[0]) * 2.0 * math.pi
  return BuiltinPositionActuatorCfg(
    target_names_expr=tuple(targets),
    transmission_type=transmission_type,
    stiffness=round(armature * natural_freq**2, 3),
    damping=round(2.0 * DAMPING_RATIO * armature * natural_freq, 3),
    effort_limit=effort_limit,
    armature=armature if override else None,
    delay_min_lag=COMMAND_DELAY_MIN_LAG,
    delay_max_lag=COMMAND_DELAY_MAX_LAG,
    delay_update_period=COMMAND_DELAY_UPDATE_PERIOD,
  )


def _actuators() -> tuple[BuiltinPositionActuatorCfg, ...]:
  """A position actuator on every screw, on the two actuators of the waist, and on
  the arm joints.

  A screw takes the armature of its joint in the MJCF and the effort limit of its
  motor there, and an actuator of the waist those of its tendon and of its motor;
  those that share both, and a natural frequency, share a config. The arms take
  both from the simple model, whose values are those of the datasheets: the MJCF's
  differ. Those of a config of it that do not share a natural frequency take a
  config each.
  """
  spec = mujoco.MjSpec.from_file(str(KANGAROO_FULL_XML))
  kept = _joint_names()
  armature = {
    joint.name: float(joint.armature) for joint in spec.joints if joint.name in kept
  }
  tendon_armature = {tendon.name: float(tendon.armature) for tendon in spec.tendons}
  drives: dict[tuple[TransmissionType, float, float, float], list[str]] = {}
  for motor in spec.actuators:
    if motor.trntype == mujoco.mjtTrn.mjTRN_TENDON:
      transmission, rotor = TransmissionType.TENDON, tendon_armature[motor.target]
    elif motor.target.startswith("leg_"):
      transmission, rotor = TransmissionType.JOINT, armature[motor.target]
    else:
      continue
    drive = (
      transmission,
      rotor,
      float(motor.ctrlrange[1]),
      _natural_freq_hz(motor.target),
    )
    drives.setdefault(drive, []).append(motor.target)
  actuators = [
    _actuator(targets, rotor, effort_limit, transmission_type=transmission)
    for (transmission, rotor, effort_limit, _), targets in drives.items()
  ]
  # The joints of the waist have no actuator of their own.
  waist_joints = {
    joint for joints in KANGAROO_FULL_WAIST_TRANSMISSION.values() for joint in joints
  }
  for simple in SIMPLE_ACTUATORS:
    if simple.target_names_expr[0].startswith("leg_"):
      continue
    joints = [
      name
      for name in armature
      if name not in waist_joints
      and any(re.fullmatch(expr, name) for expr in simple.target_names_expr)
    ]
    assert simple.armature is not None and simple.effort_limit is not None
    for freq in dict.fromkeys(map(_natural_freq_hz, joints)):
      sharing = [joint for joint in joints if _natural_freq_hz(joint) == freq]
      actuators.append(
        _actuator(sharing, simple.armature, simple.effort_limit, override=True)
      )
  return tuple(actuators)


KANGAROO_FULL_ACTUATORS = _actuators()

##
# Keyframe config.
##

# Height of the base in the home keyframe with the soles on the ground: the MJCF
# has it 0.1147 m higher, at 1.02 m.
_HOME_BASE_HEIGHT = 0.906


def _home_joint_pos() -> dict[str, float]:
  """Position of every joint in the MJCF's home keyframe.

  Every joint of the leg linkages is there: left at zero they would open the loops,
  and a reset would leave the equality constraints to snap them shut.
  """
  spec = mujoco.MjSpec.from_file(str(KANGAROO_FULL_XML))
  (home,) = spec.keys
  # The base's free joint takes the first seven coordinates; the others one each.
  joints = [j for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
  qpos = list(home.qpos)[7:]
  kept = _joint_names()
  return {
    joint.name: pos
    for joint, pos in zip(joints, qpos, strict=True)
    if joint.name in kept
  }


INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, _HOME_BASE_HEIGHT),
  joint_pos=_home_joint_pos(),
  joint_vel={".*": 0.0},
)

# The positions of the waist's actuators in the home keyframe, where its joints are
# all but at zero: the offset of their actions, as the other actuators' is their
# joint's position there.
_HOME_JOINT_POS = _home_joint_pos()
KANGAROO_FULL_WAIST_ACTUATOR_HOME_POS = {
  actuator: sum(ratio * _HOME_JOINT_POS[joint] for joint, ratio in joints.items())
  for actuator, joints in KANGAROO_FULL_WAIST_TRANSMISSION.items()
}

##
# Final config.
##

KANGAROO_FULL_ARTICULATION = EntityArticulationInfoCfg(
  actuators=KANGAROO_FULL_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)


def get_kangaroo_full_robot_cfg() -> KangarooFullEntityCfg:
  """Get a fresh Kangaroo full-model robot configuration instance."""
  return KangarooFullEntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_kangaroo_full_spec,
    articulation=KANGAROO_FULL_ARTICULATION,
  )


# A quarter of the effort limit over the stiffness, of each actuator, by the joint or
# the tendon it drives: that of its drive, or of the natural frequency
# ACTION_SCALE_FREQ_HZ_OF gives it.
KANGAROO_FULL_ACTION_SCALE: dict[str, float] = {}
for _a in KANGAROO_FULL_ACTUATORS:
  assert _a.effort_limit is not None
  for _name in _a.target_names_expr:
    _freq = _frequency(_name, ACTION_SCALE_FREQ_HZ_OF)
    _stiffness = _a.stiffness
    if _freq is not None and _a.armature is not None:
      _stiffness = _a.armature * (2.0 * math.pi * _freq) ** 2
    elif _freq is not None:  # A screw or the waist: its armature is the MJCF's.
      _stiffness *= (_freq / _natural_freq_hz(_name)) ** 2
    KANGAROO_FULL_ACTION_SCALE[_name] = 0.25 * _a.effort_limit / _stiffness
for _expr, _ in (*NATURAL_FREQ_HZ_OF, *ACTION_SCALE_FREQ_HZ_OF):
  assert any(re.fullmatch(_expr, _name) for _name in KANGAROO_FULL_ACTION_SCALE), (
    f"No actuated joint matches '{_expr}'"
  )

# The simulated joints the actuators move, whose limits are to keep off: those the
# actuators are on and, for the waist's, the two its differential moves.
KANGAROO_FULL_ACTUATED_JOINT_NAMES = tuple(
  dict.fromkeys(
    joint
    for _name in KANGAROO_FULL_ACTION_SCALE
    for joint in KANGAROO_FULL_WAIST_TRANSMISSION.get(_name, (_name,))
  )
)


if __name__ == "__main__":
  import mujoco.viewer as viewer
  from mjlab.entity.entity import Entity

  robot = Entity(get_kangaroo_full_robot_cfg())

  viewer.launch(robot.spec.compile())
