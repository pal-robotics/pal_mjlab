"""Puts robots and the scenarios they are in into a simulation, for any task."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.entity import EntityCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.scene import SceneCfg
from mjlab.sensor import SensorCfg
from mjlab.terrains import TerrainEntityCfg

from pal_mjlab.photoreal.demo_scene import dressed_robot_spec
from pal_mjlab.robots import get_kangaroo_moving_grippers_robot_cfg
from pal_mjlab.tasks.manipulation.box_catalog import BOXES
from pal_mjlab.tasks.manipulation.scenarios.places import Places, places
from pal_mjlab.tasks.manipulation.scenarios.scenario import (
  SCENE_FIELDS,
  Scenario,
  Values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# The hands are raised close to the body, 13 cm over the highest rim and out of the camera's
# picture. Hanging, they would be under the table's top, and the shortest way to the box
# would lead through it.
_HANDS_UP = {
  "arm_left_1_joint": 0.4,
  "arm_right_1_joint": -0.4,
  "arm_.*_4_joint": 2.2,
  "arm_.*_6_joint": -0.6,
}


def scene_cfg(
  num_envs: int, scenarios: Sequence[Scenario], sensors: tuple[SensorCfg, ...] = ()
) -> SceneCfg:
  """The robot, with all that the scenarios bring. What two of them describe alike under the
  same name, such as the small box, is there once."""
  if len({one.name for one in scenarios}) < len(scenarios):
    raise ValueError("two scenarios have the same name")
  robot = get_kangaroo_moving_grippers_robot_cfg()
  joint_pos = {**robot.init_state.joint_pos, **_HANDS_UP}
  entities: dict[str, EntityCfg] = {
    "robot": replace(
      robot,
      spec_fn=dressed_robot_spec,
      init_state=replace(robot.init_state, joint_pos=joint_pos),
    )
  }
  for scenario in scenarios:
    for name, entity in scenario.entities().items():
      if name in entities and entities[name] != entity:
        raise ValueError(f"{scenario.name} brings another entity called {name}")
      entities[name] = entity
  return SceneCfg(
    num_envs=num_envs,
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities=entities,
    sensors=sensors,
  )


def _box_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  spec.add_material(name="paint", rgba=[0.5, 0.35, 0.2, 1], roughness=0.8, metallic=0)
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint()
  half = [0.06, 0.025, 0.025]
  kind = mujoco.mjtGeom.mjGEOM_BOX
  body.add_geom(name="box", type=kind, size=half, mass=0.2, material="paint")
  return spec


def box_cfg(parked: tuple[float, float, float] = (-25.0, 0.0, 0.05)) -> EntityCfg:
  """A small cardboard box that lies behind the robot until `put_box` gives it a size and a
  place."""
  return EntityCfg(spec_fn=_box_spec, init_state=EntityCfg.InitialStateCfg(pos=parked))


def _crate_spec(name: str) -> mujoco.MjSpec:
  spec = BOXES[name]()
  # Crates start where they are parked: in the air and without weight, so that they touch
  # nothing. Whoever uses one gives it its weight back.
  spec.body("eurobox").gravcomp = 1.0
  return spec


def crate_cfg(name: str, parked: tuple[float, float, float]) -> EntityCfg:
  """A crate of the catalogue `BOXES` that hangs in the air until a scenario uses it."""
  return EntityCfg(
    spec_fn=partial(_crate_spec, name),
    init_state=EntityCfg.InitialStateCfg(pos=parked),
  )


class share_out:
  """Startup event: gives every robot its scenario, and masses of its own, which `build` can
  write.

  If a reset event required these fields, mjlab would recompute all constants of all robots
  after it. With 4,096 robots that takes half as long as a control step, and there is a
  reset at almost every step. `build` writes the few constants that depend on them.

  Parameters: `scenarios`, and `shares`, how many of the robots each gets, by its name.
  """

  model_fields = ("body_mass", "body_inertia")

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
    scenarios, shares = cfg.params["scenarios"], cfg.params["shares"]
    here = Places(env, [(scenario, shares[scenario.name]) for scenario in scenarios])
    # Observations are asked for their shapes before the first reset. mjlab makes the
    # events before them.
    for scenario in scenarios:
      here.start_with(
        scenario, scenario.draw_layout(env, env.num_envs, scenario.ranges)
      )
    here.register()

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, **params: Any
  ) -> None:
    """mjlab did it, because of the fields above."""


def scene_events(
  scenarios: Sequence[Scenario], shares: dict[str, float] | None = None
) -> dict[str, EventTermCfg]:
  """What puts up the scenes, in this order. With one scenario its event is called
  `scene`, with several there is a `scene_<name>` for each."""
  sharing = {"scenarios": tuple(scenarios), "shares": shares or _equal(scenarios)}
  events = {
    "scenarios": EventTermCfg(func=share_out, mode="startup", params=sharing),
    "pose": EventTermCfg(func=reset_scene_to_default, mode="reset"),
  }
  for scenario in scenarios:
    events[term_name("scene", scenario, scenarios)] = EventTermCfg(
      func=arrange,
      mode="reset",
      params={"scenario": scenario, "ranges": scenario.ranges},
    )
  return events


def _equal(scenarios: Sequence[Scenario]) -> dict[str, float]:
  return {scenario.name: 1.0 for scenario in scenarios}


def term_name(term: str, scenario: Scenario, among: Sequence[Scenario]) -> str:
  """What a term is called that each scenario has one of."""
  return term if len(among) == 1 else f"{term}_{scenario.name}"


@requires_model_fields(*SCENE_FIELDS)
def arrange(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, scenario: Scenario, ranges: Any
) -> None:
  """Reset event: another scene for every robot of this scenario."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = places(env).in_scenario(scenario, env_ids)
  if len(env_ids) > 0:
    build(env, env_ids, *scenario.draw(env, len(env_ids), ranges))


def build(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, layout: Values, poses: Values
) -> None:
  """Give these robots, all of one scenario, these scenes, at rest. For events that require
  `SCENE_FIELDS`, in an environment with the event `share_out`.

  `layout` has a row per robot, as in `Places.layouts`. The poses, (len(env_ids), 7), are from
  the robot's origin.
  """
  here = places(env)
  scenario = here.scenario_of(env_ids)
  here.remember(env_ids, scenario, layout)
  scenario.put_up(env, env_ids, layout, poses)
  # The rest: what every subtree weighs, and the bounds of the geoms. It is quick, and this
  # may be called where no event manager does it afterwards.
  env.sim.recompute_constants(mjwarp.SetConstGroup.FIXED)


def put_box(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  name: str,
  half: torch.Tensor,
  mass: torch.Tensor,
  pose: torch.Tensor,
) -> None:
  """Give a box made by `box_cfg` its size, (n, 3) half of each side, its weight and its place,
  (n, 7) from the robot's origin."""
  model, ids = env.sim.model, env.scene[name].indexing
  squares = half**2
  inertia = mass[:, None] / 3 * (squares.sum(1, keepdim=True) - squares)
  model.geom_size[env_ids, ids.geom_ids[0]] = half
  model.body_mass[env_ids, ids.body_ids[0]] = mass
  model.body_inertia[env_ids, ids.body_ids[0]] = inertia
  # Of a free body: the inverse of its mass, and the mean inverse of its inertia.
  inverse = torch.stack([1 / mass, (1 / inertia).mean(1)], 1)
  model.body_invweight0[env_ids, ids.body_ids[0]] = inverse
  model.dof_invweight0[env_ids[:, None], ids.free_joint_v_adr] = (
    inverse.repeat_interleave(3, 1)
  )
  put(env, env_ids, name, pose)


def put(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, name: str, place: torch.Tensor
) -> None:
  """Stand an entity still at a pose, (len(env_ids), 7) from the robot's origin."""
  entity, pose = env.scene[name], place.clone()
  pose[:, :3] += env.scene.env_origins[env_ids]
  if entity.is_mocap:
    entity.write_mocap_pose_to_sim(pose, env_ids)
    return
  entity.write_root_link_pose_to_sim(pose, env_ids)
  entity.write_root_link_velocity_to_sim(pose.new_zeros((len(pose), 6)), env_ids)
