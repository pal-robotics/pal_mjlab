"""An environment to film: Kangaroo stands at a table that is never the same.

It has no rewards. It shows how a task uses the camera, and what its images look like.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import SimulationCfg
from mjlab.tasks.manipulation.mdp.observations import camera_rgb
from mjlab.terrains import TerrainEntityCfg

from pal_mjlab.photoreal.demo_scene import (
  CLUTTER,
  MATERIALS,
  OBJECT_MASS,
  TABLE_EDGE,
  TABLE_SIZE,
  manipulation_scene_cfg,
  table_parts,
)
from pal_mjlab.photoreal.randomize import VARIED, PhotorealRanges, randomize_look
from pal_mjlab.photoreal.sensor import PhotorealCamera, PhotorealCameraCfg
from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import grasping_solver_cfg
from pal_mjlab.tasks.manipulation.mdp.actions import UpperBodyActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_AWAY = 30.0
"""Metres behind the robot, where the clutter that is not on the table lies."""


@dataclass(frozen=True)
class TableRanges:
  """Metres and degrees, drawn evenly."""

  height: tuple[float, float] = (0.6, 1.0)
  depth: tuple[float, float] = (0.5, 0.8)
  width: tuple[float, float] = (1.0, 1.6)
  box_side: tuple[float, float] = (0.05, 0.3)
  box_turn: tuple[float, float] = (-45.0, 45.0)
  most_clutter: int = len(CLUTTER)


VARIED_TABLE = TableRanges()


@requires_model_fields("geom_pos", "geom_size", "body_inertia")
def arrange_table(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  sensor_name: str,
  ranges: TableRanges = VARIED_TABLE,
) -> None:
  """Reset event: another table, another box, and some of the clutter around it."""
  camera = env.scene[sensor_name]
  assert isinstance(camera, PhotorealCamera)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  draw = camera.dice.roll(env_ids, 11 + 3 * len(CLUTTER)).split(1, 1)
  rolls = iter(column[:, 0] for column in draw)

  def between(limits: tuple[float, float]) -> torch.Tensor:
    return limits[0] + (limits[1] - limits[0]) * next(rolls)

  model, scene = env.sim.model, env.scene
  height, depth, width = map(between, (ranges.height, ranges.depth, ranges.width))
  table = scene["table"].indexing.geom_ids
  places, sizes = table_parts(height, depth, width)
  model.geom_pos[env_ids[:, None], table] = places
  model.geom_size[env_ids[:, None], table] = sizes

  box = torch.stack([between(ranges.box_side) for _ in range(3)], 1) / 2
  squares = box**2
  inertia = OBJECT_MASS / 3 * (squares.sum(1, keepdim=True) - squares)
  model.geom_size[env_ids, scene["box"].indexing.geom_ids[0]] = box
  model.body_inertia[env_ids, scene["box"].indexing.body_ids[0]] = inertia

  def put(name: str, x, y, up, turn) -> None:
    half, zero = torch.deg2rad(turn) / 2, torch.zeros_like(turn)
    position = torch.stack([x, y, up], 1) + scene.env_origins[env_ids]
    quat = torch.stack([torch.cos(half), zero, zero, torch.sin(half)], 1)
    pose = torch.cat([position, quat], 1)
    scene[name].write_root_link_pose_to_sim(pose, env_ids)
    still = torch.zeros((len(env_ids), 6), device=env.device)
    scene[name].write_root_link_velocity_to_sim(still, env_ids)

  # The box's corners stay on the table and off the clutter, which lies beside it.
  reach = box[:, :2].norm(dim=1)
  x = TABLE_EDGE + reach + (depth - 2 * reach).clamp(min=0) * next(rolls)
  y = 0.12 * (2 * next(rolls) - 1)
  put("box", x, y, height + box[:, 2], between(ranges.box_turn))

  wanted = (next(rolls) * (ranges.most_clutter + 1)).long()
  first = (next(rolls) * len(CLUTTER)).long()
  for number, name in enumerate(CLUTTER):
    on_table = (number - first) % len(CLUTTER) < wanted
    # How high its centre is over what it stands on.
    half = scene[name].data.default_root_state[env_ids, 2] - TABLE_SIZE[0]
    near, side = number % 2, 1 if number < 2 else -1
    x = TABLE_EDGE + depth * (0.27 + 0.46 * near) + 0.06 * (next(rolls) - 0.5)
    aside = 0.36 + 0.05 * next(rolls)
    turn = 360 * next(rolls)
    place = [x, side * aside, height + half]
    away = [0 * x - _AWAY, 0 * x + number, half]
    chosen = [torch.where(on_table, a, b) for a, b in zip(place, away, strict=True)]
    put(name, *chosen, turn)


def demo_env_cfg(
  num_envs: int,
  packs: tuple[str, ...],
  textures: str = "",
  ranges: PhotorealRanges = VARIED,
  table: TableRanges | None = VARIED_TABLE,
  episode_length_s: float = 2.0,
  controller: str = "wbc_v2009",
) -> ManagerBasedRlEnvCfg:
  """Without `table` ranges the table stays as `manipulation_scene_cfg` has it.

  The controller keeps the robot on its feet; see `UpperBodyActionCfg`.
  """
  camera = PhotorealCameraCfg(name="camera", packs=packs, textures=textures)
  scene = manipulation_scene_cfg(num_envs, (camera,))
  scene.terrain = TerrainEntityCfg(terrain_type="plane")
  materials = MATERIALS if textures else {k: "" for k in MATERIALS}
  seen = {"sensor_name": "camera"}
  look = {**seen, "ranges": ranges, "materials": materials}
  cfg = ManagerBasedRlEnvCfg(
    scene=scene,
    observations={
      "camera": ObservationGroupCfg(
        terms={"rgb": ObservationTermCfg(func=camera_rgb, params=seen)}
      )
    },
    actions={
      "upper_body": UpperBodyActionCfg(controller=controller),
      "grippers": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=("gripper_.*_finger_joint",),
        use_default_offset=True,
      ),
    },
    events={
      "pose": EventTermCfg(func=reset_scene_to_default, mode="reset"),
      "table": EventTermCfg(
        func=arrange_table, mode="reset", params={**seen, "ranges": table}
      ),
      "look": EventTermCfg(func=randomize_look, mode="reset", params=look),
    },
    terminations={"time_out": TerminationTermCfg(func=time_out, time_out=True)},
    sim=SimulationCfg(nconmax=120, njmax=600, mujoco=grasping_solver_cfg()),
    decimation=4,
    episode_length_s=episode_length_s,
  )
  if table is None:
    del cfg.events["table"]
  return cfg
