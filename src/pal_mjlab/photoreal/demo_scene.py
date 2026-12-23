"""Kangaroo at a table with a box and clutter, to look at images and to time them."""

from dataclasses import replace

import mujoco
import torch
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
TABLE_EDGE = 0.42
"""How far the table is from the robot, metres."""
TABLE_SIZE = (0.8, 0.6, 1.2)
"""Height, depth and width, metres."""
OBJECT_MASS = 0.3
CLUTTER = ("can", "ball", "book", "bowl")
MATERIALS = {
  "table/top": "table",
  "(box|can|ball|book|bowl)/paint": "box",
  "table/legs": "",
  "robot/photoreal_.*": "",
}
"""What `randomize_look` may change here."""


def _table_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  spec.add_material(name="top", rgba=[0.55, 0.38, 0.24, 1], roughness=0.5, metallic=0)
  spec.add_material(name="legs", rgba=[0.62, 0.63, 0.65, 1], roughness=0.3, metallic=1)
  table = spec.worldbody.add_body(name="table")
  names = ("top", "leg_1", "leg_2", "leg_3", "leg_4")
  places, sizes = table_parts(*(torch.tensor([size]) for size in TABLE_SIZE))
  for name, place, size in zip(names, places[0], sizes[0], strict=True):
    table.add_geom(
      name=name,
      type=_GEOM.mjGEOM_BOX,
      size=size.tolist(),
      pos=place.tolist(),
      material="top" if name == "top" else "legs",
    )
  return spec


def table_parts(
  height: torch.Tensor, depth: torch.Tensor, width: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """The places and half sizes of a table's top and four legs, (n, 5, 3) each.

  Its near edge is over the table's origin, whatever its size.
  """
  leg, edge = torch.full_like(height, 0.02), 0.04
  half = (height - 2 * leg) / 2
  places = [torch.stack([depth / 2, 0 * width, height - leg], 1)]
  sizes = [torch.stack([depth / 2, width / 2, leg], 1)]
  for far in (0, 1):
    for side in (-1, 1):
      x = edge + far * (depth - 2 * edge)
      places.append(torch.stack([x, side * (width / 2 - edge), half], 1))
      sizes.append(torch.stack([leg, leg, half], 1))
  return torch.stack(places, 1), torch.stack(sizes, 1)


def _object_cfg(shape, size, rgba, roughness, metallic, pos) -> EntityCfg:
  def spec_fn() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.add_material(name="paint", rgba=rgba, roughness=roughness, metallic=metallic)
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint()
    body.add_geom(
      name="object", type=shape, size=size, mass=OBJECT_MASS, material="paint"
    )
    return spec

  x, y, up = pos
  position = (TABLE_EDGE + x, y, TABLE_SIZE[0] + up)
  return EntityCfg(spec_fn=spec_fn, init_state=EntityCfg.InitialStateCfg(pos=position))


def _dressed_robot_spec() -> mujoco.MjSpec:
  spec = get_kangaroo_moving_grippers_robot_cfg().spec_fn()
  dress(spec)
  return spec


def manipulation_scene_cfg(
  num_envs: int, sensors: tuple[SensorCfg, ...] = ()
) -> SceneCfg:
  robot = get_kangaroo_moving_grippers_robot_cfg()
  joint_pos = {**robot.init_state.joint_pos, **_ARMS_FORWARD}
  box, cylinder, ball = _GEOM.mjGEOM_BOX, _GEOM.mjGEOM_CYLINDER, _GEOM.mjGEOM_SPHERE
  red, blue, green = [0.72, 0.08, 0.07, 1], [0.08, 0.2, 0.6, 1], [0.1, 0.35, 0.15, 1]
  cream, metal = [0.75, 0.68, 0.5, 1], [0.8, 0.8, 0.82, 1]
  tall, wide, thin = [0.033, 0.055, 0], [0.045, 0.04, 0], [0.105, 0.075, 0.012]
  return SceneCfg(
    num_envs=num_envs,
    entities={
      "robot": replace(
        robot,
        spec_fn=_dressed_robot_spec,
        init_state=replace(robot.init_state, joint_pos=joint_pos),
      ),
      "table": EntityCfg(
        spec_fn=_table_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(TABLE_EDGE, 0, 0)),
      ),
      "box": _object_cfg(box, [0.08, 0.1, 0.06], red, 0.5, 0, (0.24, 0.02, 0.06)),
      "can": _object_cfg(cylinder, tall, blue, 0.35, 0, (0.3, -0.24, 0.055)),
      "ball": _object_cfg(ball, [0.035, 0, 0], metal, 0.15, 1, (0.18, -0.3, 0.035)),
      "book": _object_cfg(box, thin, green, 0.6, 0, (0.35, 0.32, 0.012)),
      "bowl": _object_cfg(cylinder, wide, cream, 0.3, 0, (0.15, 0.3, 0.04)),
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
