"""Where episodes start: at stored states, mostly at those the policy learns most from."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import recompute_groups

from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import GripperActuator
from pal_mjlab.tasks.manipulation.mdp.actions import ResumableAction
from pal_mjlab.tasks.manipulation.packing.scene import (
  CRATE_ENTITIES,
  SCENE_FIELDS,
  build,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

KINDS = (
  "real",
  "in_hand",
  "over_crate",
  "inside",
  "own_loose",
  "own_held",
  "own_over",
)
"""The real start, those of the library of grasps, and moments of the policy's own."""


class StartStates:
  """Whole states of the scene, a row each, that any robot can go on from.

  `values` holds the poses and speeds of robot, box and crate, as MuJoCo has them but from
  the robot's origin, what `build` needs for the same table, box and crate, and what the
  actions and the grippers remember. `kind` is a number of `KINDS`.
  """

  def __init__(self, values: dict[str, torch.Tensor]) -> None:
    self.values = values

  def __len__(self) -> int:
    return len(self.kind)

  @property
  def kind(self) -> torch.Tensor:
    return self.values["kind"]

  @classmethod
  def capture(
    cls, env: ManagerBasedRlEnv, env_ids: torch.Tensor, kind: torch.Tensor | int = 0
  ) -> StartStates:
    """The states of these robots now, at the end of a control step."""
    layout = {name: value[env_ids] for name, value in env.extras["packing"].items()}
    values = {f"layout/{name}": value for name, value in layout.items()}
    origins = env.scene.env_origins[env_ids]
    for name, (places, speeds) in _addresses(env, layout["crate"]).items():
      pose = env.sim.data.qpos[env_ids[:, None], places]
      pose[:, :3] -= origins
      values[f"{name}/pose"] = pose
      values[f"{name}/speed"] = env.sim.data.qvel[env_ids[:, None], speeds]
    for name, memory in _memories(env).items():
      for part, value in memory.state(env_ids).items():
        values[f"{name}/{part}"] = value
    values["kind"] = torch.zeros_like(layout["crate"]) + kind
    return cls(values)

  def apply(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, rows: torch.Tensor
  ) -> None:
    """Put these robots into these rows. For reset events that require `SCENE_FIELDS`."""
    values = {name: value[rows] for name, value in self.values.items()}

    def part(name: str) -> dict[str, torch.Tensor]:
      start = f"{name}/"
      return {
        k.removeprefix(start): v for k, v in values.items() if k.startswith(start)
      }

    layout = part("layout")
    build(env, env_ids, layout, values["box/pose"], values["crate/pose"])
    origins = env.scene.env_origins[env_ids]
    for name, (places, speeds) in _addresses(env, layout["crate"]).items():
      pose = values[f"{name}/pose"]
      pose[:, :3] += origins
      env.sim.data.qpos[env_ids[:, None], places] = pose
      env.sim.data.qvel[env_ids[:, None], speeds] = values[f"{name}/speed"]
    for name, memory in _memories(env).items():
      memory.restore(env_ids, part(name))

  def take(self, rows: torch.Tensor) -> StartStates:
    return StartStates({name: value[rows] for name, value in self.values.items()})

  def put(self, rows: torch.Tensor, states: StartStates) -> None:
    for name, value in self.values.items():
      value[rows] = states.values[name]

  @staticmethod
  def join(parts: list[StartStates]) -> StartStates:
    names = parts[0].values
    return StartStates(
      {k: torch.cat([part.values[k] for part in parts]) for k in names}
    )

  def save(self, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({name: value.cpu() for name, value in self.values.items()}, path)

  @classmethod
  def load(cls, path: Path, device: str) -> StartStates:
    return cls(torch.load(path, map_location=device, weights_only=True))


def start_at(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  states: StartStates,
  rows: torch.Tensor,
) -> None:
  """Reset these robots into these rows, whatever the environment's events are."""
  env.sim.reset(env_ids)
  env.scene.reset(env_ids)
  states.apply(env, env_ids, rows)
  finish_scene(env)
  env.action_manager.reset(env_ids)
  env.scene.write_data_to_sim(env_ids)
  env.sim.forward()


def finish_scene(env: ManagerBasedRlEnv) -> None:
  """What mjlab does after a reset event, for a scene built outside of one: recompute the
  masses of whole bodies and the bounds of the geoms. Without it boxes fly off."""
  env.sim.recompute_constants(recompute_groups(SCENE_FIELDS, env.sim.mj_model))


def _addresses(
  env: ManagerBasedRlEnv, crate: torch.Tensor
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
  """Where MuJoCo keeps the positions and speeds of what moves, given the crates in use:
  (n, ...) each, or (1, ...) if it is the same for every robot."""
  robot, box = env.scene["robot"].indexing, env.scene["box"].indexing
  crates = [env.scene[name].indexing for name in CRATE_ENTITIES]
  return {
    "robot": (
      torch.cat([robot.free_joint_q_adr, robot.joint_q_adr])[None],
      torch.cat([robot.free_joint_v_adr, robot.joint_v_adr])[None],
    ),
    "box": (box.free_joint_q_adr[None], box.free_joint_v_adr[None]),
    "crate": (
      torch.stack([one.free_joint_q_adr for one in crates])[crate],
      torch.stack([one.free_joint_v_adr for one in crates])[crate],
    ),
  }


def _memories(env: ManagerBasedRlEnv) -> dict[str, ResumableAction | GripperActuator]:
  """What remembers something from step to step that a reset clears."""
  actions = env.action_manager
  terms = {name: actions.get_term(name) for name in actions.active_terms}
  found = {name: t for name, t in terms.items() if isinstance(t, ResumableAction)}
  for actuator in env.scene["robot"].actuators:
    if isinstance(actuator, GripperActuator):
      found["fingers"] = actuator
  return found


def shares_of_kinds(success: torch.Tensor, stored: torch.Tensor) -> torch.Tensor:
  """How often each kind is used, given its success, and whether there are any of it.

  Real starts get as much as they succeed and at least a fifth. The rest goes mostly to
  kinds that succeed about two times in three, where there is the most to learn.
  """
  weight = torch.exp(-(((success - 2 / 3) / 0.2) ** 2)) + 0.05
  weight = weight * stored
  weight[0] = 0.0
  rest = weight.sum()
  real = torch.where(rest > 0, success[0].clamp(min=0.2), 1.0)
  shares = weight / rest.clamp(min=1e-9) * (1 - real)
  shares[0] = real
  return shares


class RecentSuccess:
  """The share of each kind's last episodes that succeeded, and 0.5 before the first."""

  def __init__(self, episodes: int, device: str) -> None:
    self._last = torch.zeros((len(KINDS), episodes), device=device)
    self._count = [0] * len(KINDS)

  def add(self, kind: torch.Tensor, success: torch.Tensor) -> None:
    """Take note of episodes that ended. Those of kind -1 do not count."""
    episodes = self._last.shape[1]
    for number, count in enumerate(self._count):
      new = success[kind == number][-episodes:].float()
      places = torch.arange(count, count + len(new), device=new.device) % episodes
      self._last[number, places] = new
      self._count[number] += len(new)

  def mean(self) -> torch.Tensor:
    known = torch.tensor(self._count, device=self._last.device)
    known = known.clamp(max=self._last.shape[1])
    return torch.where(known > 0, self._last.sum(1) / known.clamp(min=1), 0.5)
