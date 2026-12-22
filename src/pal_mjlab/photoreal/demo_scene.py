"""Kangaroo at a table with three objects, to look at images and to time them."""

from dataclasses import replace

import mujoco
from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import SensorCfg
from mjlab.sim.sim import Simulation

from pal_mjlab.photoreal.materials import dress
from pal_mjlab.robots import get_kangaroo_moving_grippers_robot_cfg

_GEOM = mujoco.mjtGeom
_ARMS_FORWARD = {
  "arm_left_1_joint": 0.24,
  "arm_right_1_joint": -0.24,
  "arm_.*_2_joint": 1.32,
  "arm_left_3_joint": 1.57,
  "arm_right_3_joint": -1.57,
  "arm_.*_4_joint": 1.75,
}
_TABLE_TOP = 0.8


def _table_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  spec.add_material(name="wood", rgba=[0.55, 0.38, 0.24, 1], roughness=0.5, metallic=0)
  spec.add_material(name="steel", rgba=[0.62, 0.63, 0.65, 1], roughness=0.3, metallic=1)
  table = spec.worldbody.add_body(name="table")
  table.add_geom(
    name="top",
    type=_GEOM.mjGEOM_BOX,
    size=[0.3, 0.6, 0.02],
    pos=[0, 0, _TABLE_TOP - 0.02],
    material="wood",
  )
  for x in (-0.26, 0.26):
    for y in (-0.55, 0.55):
      half = (_TABLE_TOP - 0.04) / 2
      table.add_geom(
        type=_GEOM.mjGEOM_BOX,
        size=[0.02, 0.02, half],
        pos=[x, y, half],
        material="steel",
      )
  return spec


def _object_cfg(shape, size, rgba, roughness, metallic, pos) -> EntityCfg:
  def spec_fn() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.add_material(name="paint", rgba=rgba, roughness=roughness, metallic=metallic)
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint()
    body.add_geom(name="object", type=shape, size=size, mass=0.2, material="paint")
    return spec

  return EntityCfg(spec_fn=spec_fn, init_state=EntityCfg.InitialStateCfg(pos=pos))


def _dressed_robot_spec() -> mujoco.MjSpec:
  spec = get_kangaroo_moving_grippers_robot_cfg().spec_fn()
  dress(spec)
  return spec


def manipulation_scene_cfg(
  num_envs: int, sensors: tuple[SensorCfg, ...] = ()
) -> SceneCfg:
  robot = get_kangaroo_moving_grippers_robot_cfg()
  joint_pos = {**robot.init_state.joint_pos, **_ARMS_FORWARD}
  top = _TABLE_TOP
  return SceneCfg(
    num_envs=num_envs,
    entities={
      "robot": replace(
        robot,
        spec_fn=_dressed_robot_spec,
        init_state=replace(robot.init_state, joint_pos=joint_pos),
      ),
      "table": EntityCfg(
        spec_fn=_table_spec, init_state=EntityCfg.InitialStateCfg(pos=(0.72, 0, 0))
      ),
      "cube": _object_cfg(
        _GEOM.mjGEOM_BOX,
        [0.03, 0.03, 0.03],
        [0.72, 0.08, 0.07, 1],
        0.4,
        0,
        (0.62, 0.12, top + 0.03),
      ),
      "can": _object_cfg(
        _GEOM.mjGEOM_CYLINDER,
        [0.033, 0.055, 0],
        [0.08, 0.2, 0.6, 1],
        0.35,
        0,
        (0.7, -0.13, top + 0.055),
      ),
      "ball": _object_cfg(
        _GEOM.mjGEOM_SPHERE,
        [0.035, 0, 0],
        [0.8, 0.8, 0.82, 1],
        0.15,
        1,
        (0.6, -0.02, top + 0.035),
      ),
    },
    sensors=sensors,
  )


def write_default_state(scene: Scene, sim: Simulation) -> None:
  """Put every entity where its configuration starts it."""
  for entity in scene.entities.values():
    if not entity.is_fixed_base:
      state = entity.data.default_root_state.clone()
      state[:, :3] += scene.env_origins
      entity.write_root_state_to_sim(state)
    if entity.is_articulated:
      entity.write_joint_state_to_sim(
        entity.data.default_joint_pos, entity.data.default_joint_vel
      )
  sim.forward()
