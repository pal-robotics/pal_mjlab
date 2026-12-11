"""Pal Robotics KANGAROO constants."""

from pathlib import Path
import re

import mujoco
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from pal_mjlab import PAL_MJLAB_SRC_PATH

# There are multiple variants of the KANGAROO robot. For simplicity, we only implemented the following:
# - kangaroo: simplified model with 4 DoF per arm and a fake forearm
# - kangaroo_hands: simplified model with 5 DoF per arm and a Seed Robotics hand (its 2-DoF wrist, fingers fixed)
# - kangaroo_gripper: simplified model with 7 DoF per arm and a gripper
# - kangaroo_full: full model with 4 DoF per arm and a fake forearm

REGEX_LEG_LENGTH_JOINTS_ONLY = r"leg_.*_length_joint"
REGEX_ALL_ACTUATED_JOINTS = r"^(?!leg_.*_femur_joint$|leg_.*_knee_joint$).*$"
REGEX_FEMUR_AND_KNEE_LINKS = (
  r"^(leg_left_femur_link|leg_right_femur_link|leg_left_knee_link|leg_right_knee_link)$"
)

KANGAROO_PATH = PAL_MJLAB_SRC_PATH / "robots" / "pal_kangaroo" / "xmls"
KANGAROO_XML = KANGAROO_PATH / "kangaroo.xml"
KANGAROO_LOWER_BODY_XML = KANGAROO_PATH / "kangaroo_lower_body.xml"
KANGAROO_HANDS_XML = KANGAROO_PATH / "kangaroo_hands.xml"
KANGAROO_GRIPPERS_XML = KANGAROO_PATH / "kangaroo_grippers.xml"

for p in [
  KANGAROO_PATH,
  KANGAROO_XML,
  KANGAROO_LOWER_BODY_XML,
  KANGAROO_HANDS_XML,
  KANGAROO_GRIPPERS_XML,
]:
  assert p.exists(), f"Missing: {p}"

##
# Actuator Parameters (BeyondMimic methodology)
##

NATURAL_FREQ_LEGS = 3.5 * 2.0 * 3.1415926535  # 3.5Hz
NATURAL_FREQ_ARMS = 3.5 * 2.0 * 3.1415926535  # 1Hz
DAMPING_RATIO = 2.0

DEFAULT_ACTION_SCALE_FACTOR = 0.25

HIP_XY_CONVEX_HULL_POINTS = torch.tensor(
  [
    [-0.742, 0.035],
    [-0.742, -0.094],
    [-0.742, -0.167],
    [-0.707, -0.243],
    [-0.655, -0.349],
    [-0.61, -0.411],
    [-0.344, -0.413],
    [-0.061, -0.41],
    [0.307, -0.404],
    [0.486, -0.4],
    [0.55, -0.354],
    [0.638, -0.282],
    [0.709, -0.186],
    [0.72, -0.081],
    [0.722, 0.054],
    [0.708, 0.18],
    [0.641, 0.301],
    [0.531, 0.389],
    [0.448, 0.45],
    [0.171, 0.453],
    [-0.164, 0.455],
    [-0.434, 0.461],
    [-0.605, 0.467],
    [-0.659, 0.404],
    [-0.713, 0.309],
    [-0.742, 0.222],
    [-0.742, 0.133],
  ]
)

ANKLE_XY_CONVEX_HULL_POINTS = torch.tensor(
  [
    [0.707, 0.005],
    [0.648, 0.112],
    [0.576, 0.23],
    [0.484, 0.38],
    [0.443, 0.439],
    [0.266, 0.443],
    [0.008, 0.441],
    [-0.293, 0.45],
    [-0.46, 0.448],
    [-0.505, 0.379],
    [-0.594, 0.244],
    [-0.686, 0.098],
    [-0.744, 0.001],
    [-0.688, -0.099],
    [-0.604, -0.231],
    [-0.499, -0.394],
    [-0.445, -0.472],
    [-0.254, -0.469],
    [0.005, -0.462],
    [0.232, -0.456],
    [0.429, -0.46],
    [0.475, -0.382],
    [0.583, -0.207],
    [0.665, -0.071],
  ]
)


def _calc_actuator_params(
  gear_ratio: float, motor_inertia: float, effort: float, scale: float = 1.0
) -> dict:
  """Calculate armature, stiffness, and damping for an actuator."""
  armature = scale * motor_inertia * gear_ratio**2
  stiffness = round(armature * NATURAL_FREQ_ARMS**2, 3)
  damping = round(2.0 * DAMPING_RATIO * armature * NATURAL_FREQ_ARMS, 3)
  return {
    "armature": armature,
    "stiffness": stiffness,
    "damping": damping,
    "effort_limit": effort,
  }


def _calc_leg_params(
  effort: float,
  armature: float,
  frictionloss: float,
  viscous_damping: float,
) -> dict:
  """Calculate leg actuator parameters."""
  stiffness = round(armature * NATURAL_FREQ_LEGS**2, 3)
  damping = round(2.0 * DAMPING_RATIO * armature * NATURAL_FREQ_LEGS, 3)
  return {
    "armature": armature,
    "stiffness": stiffness,
    "damping": damping,
    "effort_limit": effort,
    "frictionloss": frictionloss,
    "viscous_damping": viscous_damping,
  }


# Motor parameters: (gear_ratio, motor_inertia, effort_limit)
S_PLUS = _calc_actuator_params(121, 3.3e-05, 50)  # joint armature = 0.483
S_MINUS = _calc_actuator_params(101, 2.99e-05, 25)  # joint armature = 0.305
XS = _calc_actuator_params(101, 1.99e-05, 25)  # joint armature = 0.203
# Seed Robotics RH8D wrist: Hitec HS-5245MG servo (stall 0.43-0.54 Nm) behind a ~2:1 linkage.
# Estimates until identified (D50): ~200:1 servo gearbox x 2:1 linkage, ~0.94 g*cm^2 rotor;
# effort = the joint's ~1 Nm stall torque, as in PAL's URDF and the RH8D driver.
SEED_WRIST = _calc_actuator_params(2 * 200, 9.4e-08, 1.0)  # joint armature = 0.015

##
# MJCF & Assets
##


def _load_spec(xml_path: Path) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(xml_path))
  return spec


def get_kangaroo_spec() -> mujoco.MjSpec:
  return _load_spec(KANGAROO_XML)


def get_kangaroo_lower_body_spec() -> mujoco.MjSpec:
  return _load_spec(KANGAROO_LOWER_BODY_XML)


def get_kangaroo_hands_spec() -> mujoco.MjSpec:
  return _load_spec(KANGAROO_HANDS_XML)


def get_kangaroo_grippers_spec() -> mujoco.MjSpec:
  return _load_spec(KANGAROO_GRIPPERS_XML)


##
# Actuator Configs
##

# Legs
KANGAROO_LEG_ACTUATORS = (
  BuiltinPositionActuatorCfg(
    target_names_expr=("leg_.*_1_joint",),
    **_calc_leg_params(80.0, 0.25, 0.9, 1.65),
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=("leg_.*_2_joint",),
    **_calc_leg_params(230.0, 0.5, 4.0, 6.49),
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=("leg_.*_3_joint",),
    **_calc_leg_params(139.0, 0.2, 2.34, 2.705),
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=("leg_.*_4_joint",),
    **_calc_leg_params(140.0, 0.1, 1.25, 2.8),
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=("leg_.*_5_joint",),
    **_calc_leg_params(82.0, 0.05, 0.8, 1.0),
  ),
  # The leg length joint uses an armature calculated as
  # actuator inertia x velocity ratio. As the velocity ratio
  # is not constant, its average value was used. To compensate this
  # +- 0.5 kg randomization is added later to the armature
  BuiltinPositionActuatorCfg(
    target_names_expr=("leg_.*_length_joint",),
    **_calc_leg_params(1100.0, 4.1, None, None),
  ),
)

# Arms & Torso
KANGAROO_PELVIS_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "pelvis_1_joint",
    "pelvis_2_joint",
  ),
  **S_PLUS,
)
KANGAROO_S_PLUS_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "arm_.*_1_joint",
    "arm_.*_2_joint",
    "pelvis_1_joint",
    "pelvis_2_joint",
  ),
  **S_PLUS,
)
KANGAROO_S_MINUS_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=(r"arm_.*_(?![1267]_joint)\d+_joint",),
  **S_MINUS,
)
KANGAROO_XS_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=(r"arm_.*_(?![12345]_joint)\d+_joint",),
  **XS,
)
# The Seed Robotics RH8D wrist (flexion, adduction), in the place of the 7-DoF's arm joints 6-7, with
# its servo's estimated values (SEED_WRIST, D50).
KANGAROO_SEED_WRIST_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=(r"hand_.*_palm_(roll|pitch)_joint",),
  **SEED_WRIST,
)

COMMON_ACTUATORS = KANGAROO_LEG_ACTUATORS + (
  KANGAROO_S_PLUS_ACTUATOR_CFG,
  KANGAROO_S_MINUS_ACTUATOR_CFG,
)

KANGAROO_LOWER_BODY_ACTUATORS = KANGAROO_LEG_ACTUATORS + (KANGAROO_PELVIS_ACTUATOR_CFG,)

##
# Initial State
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.9),
  joint_pos={
    "leg_left_1_joint": -0.012,
    "leg_right_1_joint": 0.012,
    "leg_.*_2_joint": 0.054,
    "leg_left_3_joint": 0.04,
    "leg_right_3_joint": -0.04,
    "leg_.*_length_joint": 0.6,
    "leg_.*_4_joint": -0.053,
    "leg_.*_5_joint": 0.0,
    "leg_.*_femur_joint": 0.9,
    "leg_.*_knee_joint": 1.8,
    "arm_left_1_joint": 0.24,
    "arm_right_1_joint": -0.24,
    "arm_.*_2_joint": 1.32,
    "arm_left_3_joint": 1.57,
    "arm_right_3_joint": -1.57,
    "arm_.*_4_joint": 0.8,
    "pelvis_1_joint": 0.0,
    "pelvis_2_joint": 0.0,
  },
  joint_vel={".*": 0.0},
)

##
# Collision Configs
##

_FOOT_REGEX = ".*_foot.*_collision"

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(_FOOT_REGEX,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={_FOOT_REGEX: 3, ".*_collision": 1},
  priority={_FOOT_REGEX: 1, ".*_collision": 0},
  friction={_FOOT_REGEX: (0.6,)},
)

##
# Articulation Configs
##

KANGAROO_ARTICULATION = EntityArticulationInfoCfg(
  actuators=COMMON_ACTUATORS, soft_joint_pos_limit_factor=0.9
)
KANGAROO_LOWER_BODY_ARTICULATION = EntityArticulationInfoCfg(
  actuators=KANGAROO_LOWER_BODY_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)
KANGAROO_HANDS_ARTICULATION = EntityArticulationInfoCfg(
  actuators=COMMON_ACTUATORS + (KANGAROO_SEED_WRIST_ACTUATOR_CFG,),
  soft_joint_pos_limit_factor=0.9,
)
KANGAROO_GRIPPERS_ARTICULATION = EntityArticulationInfoCfg(
  actuators=COMMON_ACTUATORS + (KANGAROO_XS_ACTUATOR_CFG,),
  soft_joint_pos_limit_factor=0.9,
)


_ROBOT_CONFIGS = {
  "kangaroo": (get_kangaroo_spec, KANGAROO_ARTICULATION, FULL_COLLISION),
  "lower_body": (
    get_kangaroo_lower_body_spec,
    KANGAROO_LOWER_BODY_ARTICULATION,
    FULL_COLLISION,
  ),
  "hands": (
    get_kangaroo_hands_spec,
    KANGAROO_HANDS_ARTICULATION,
    FULL_COLLISION,
  ),
  "grippers": (
    get_kangaroo_grippers_spec,
    KANGAROO_GRIPPERS_ARTICULATION,
    FULL_COLLISION,
  ),
}


def _make_robot_cfg(variant: str) -> EntityCfg:
  spec_fn, articulation, collision = _ROBOT_CONFIGS[variant]
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(collision,),
    spec_fn=spec_fn,
    articulation=articulation,
  )


def get_kangaroo_robot_cfg() -> EntityCfg:
  return _make_robot_cfg("kangaroo")


def get_kangaroo_lower_body_robot_cfg() -> EntityCfg:
  lower_body_cfg = _make_robot_cfg("lower_body")
  # This is needed for the new feet
  lower_body_cfg.init_state.pos = (0.0, 0.0, 0.945)
  return lower_body_cfg


def get_kangaroo_hands_robot_cfg() -> EntityCfg:
  return _make_robot_cfg("hands")


def get_kangaroo_grippers_robot_cfg() -> EntityCfg:
  return _make_robot_cfg("grippers")


_EXCLUDED_JOINTS = {
  "leg_left_knee_joint",
  "leg_right_knee_joint",
  "leg_left_femur_joint",
  "leg_right_femur_joint",
}


def _joint_names(spec_fn) -> list[str]:
  return [j.name for j in spec_fn().joints if j.name]


def _build_action_scales(
  articulation: EntityArticulationInfoCfg,
  exclude: set = frozenset(),
  *,
  default_factor: float = 0.25,
  factor_overrides: dict[str, float] | None = None,
  joint_names: list[str] | None = None,
  strict: bool = True,
) -> tuple[dict, tuple]:
  """Same signature and output as the original, plus optional overrides.

  Without `factor_overrides`, behaves exactly like the original (keys are
  target_names_expr strings, no joint names needed). With overrides,
  `joint_names` is required: overrides are matched against resolved joint
  names (exact name first, then first regex fullmatch). An expression is
  emitted as-is if all its joints share one factor; otherwise it is split
  into concrete joint names.
  """
  overrides = factor_overrides or {}
  if overrides and joint_names is None:
    raise ValueError("factor_overrides requires joint_names")
  joint_names = joint_names or []
  used = set()

  def _factor_for(joint: str) -> float:
    if joint in overrides:
      used.add(joint)
      return overrides[joint]
    for pattern, value in overrides.items():
      if re.fullmatch(pattern, joint):
        used.add(pattern)
        return value
    return default_factor

  scales, names = {}, []
  for a in articulation.actuators:
    e = (
      a.effort_limit
      if isinstance(a.effort_limit, dict)
      else {n: a.effort_limit for n in a.target_names_expr}
    )
    s = (
      a.stiffness
      if isinstance(a.stiffness, dict)
      else {n: a.stiffness for n in a.target_names_expr}
    )
    for n in a.target_names_expr:
      if not (n in e and n in s and s[n]) or n in exclude:
        continue
      joints = [j for j in joint_names if re.fullmatch(n, j) and j not in exclude]
      factors = {j: _factor_for(j) for j in joints}
      if len(set(factors.values())) <= 1:
        f = next(iter(factors.values()), default_factor)
        scales[n] = f * e[n] / s[n]
        names.append(n)
      else:
        for j, f in factors.items():
          scales[j] = f * e[n] / s[n]
          names.append(j)

  unused = set(overrides) - used
  if strict and unused:
    raise ValueError(f"Action-scale overrides matched no joint: {sorted(unused)}")
  return scales, tuple(names)


KANGAROO_GRIPPERS_FACTOR_OVERRIDES = {
  r"arm_.*_[567]_joint": 8.0,
}

KANGAROO_ACTION_SCALE, KANGAROO_ACTUATOR_NAMES = _build_action_scales(
  KANGAROO_ARTICULATION, _EXCLUDED_JOINTS
)
KANGAROO_LOWER_BODY_ACTION_SCALE, KANGAROO_LOWER_BODY_ACTUATOR_NAMES = (
  _build_action_scales(KANGAROO_LOWER_BODY_ARTICULATION, _EXCLUDED_JOINTS)
)
KANGAROO_HANDS_ACTION_SCALE, KANGAROO_HANDS_ACTUATOR_NAMES = _build_action_scales(
  KANGAROO_HANDS_ARTICULATION
)
KANGAROO_GRIPPERS_ACTION_SCALE, KANGAROO_GRIPPERS_ACTUATOR_NAMES = _build_action_scales(
  KANGAROO_GRIPPERS_ARTICULATION,
  joint_names=_joint_names(get_kangaroo_grippers_spec),
  factor_overrides=KANGAROO_GRIPPERS_FACTOR_OVERRIDES,
)



##
# Closed-chain leg
##

# The knee is a passive closed chain on the hip-ankle slide (leg_*_length_joint): the femur
# (hip to knee) and the tibia (knee to ankle) are both this long, so they close an isosceles
# triangle on the slide and their joint angles follow from the leg length alone.
KANGAROO_LEG_LINK_LENGTH = 0.38  # [m]


def kangaroo_passive_leg_joints(
  joint_pos: dict[str, torch.Tensor], joint_vel: dict[str, torch.Tensor]
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
  """Position and velocity of the passive femur and knee joints that close the leg.
  Args:
    joint_pos: Joint positions by joint name; holds both ``leg_*_length_joint``.
    joint_vel: Joint velocities by joint name, likewise.
  Returns:
    (position, velocity) of each ``leg_*_femur_joint`` and ``leg_*_knee_joint``, by name.
  """
  state = {}
  for side in ("left", "right"):
    length = joint_pos[f"leg_{side}_length_joint"]
    rate = joint_vel[f"leg_{side}_length_joint"]
    sin = (length / (2.0 * KANGAROO_LEG_LINK_LENGTH)).clamp(0.0, 0.999)
    femur = torch.asin(sin)
    femur_vel = rate / (2.0 * KANGAROO_LEG_LINK_LENGTH * torch.sqrt(1.0 - sin * sin))
    state[f"leg_{side}_femur_joint"] = (femur, femur_vel)
    state[f"leg_{side}_knee_joint"] = (2.0 * femur, 2.0 * femur_vel)
  return state

if __name__ == "__main__":
  import mujoco.viewer as viewer
  from mjlab.entity.entity import Entity

  robot = Entity(get_kangaroo_robot_cfg())
  viewer.launch(robot.spec.compile())