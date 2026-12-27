"""Conveyors: what moves the crates of the picking station, and what holds them still.

A crate that a conveyor carries does not give way: its pose is that of the conveyor, and so is
its speed, which is what boxes inside are taken along by. For the solver it is a very heavy
body without weight, whose speed is set anew at every control step.

Everything stands still until something asks a conveyor to go somewhere, with `send`. The state
of each conveyor is part of the scene's layout, so that stored starts go on where they were.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_box_minus,
  quat_mul,
)

from pal_mjlab.tasks.manipulation.scenarios.places import places
from pal_mjlab.tasks.manipulation.scenarios.scenario import Scenario, Values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

HEAVY = 1000.0
"""Kilograms, of a crate that is carried. An arm that presses with 100 N for a control step
moves it by 0.02 mm."""

Way = Callable[[Values, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
"""From the layout and metres along the conveyor, (n,), to a crate's place, (n, 3), and its
turn, (n, 4), from the station's own origin."""


@dataclass(frozen=True)
class Conveyor:
  name: str
  """In the layout, a row for each robot: `<name>_at`, how many metres it has gone,
  `<name>_to`, where it is going, and `<name>_speed`, how fast at most, in m/s."""
  crates: dict[str, Way]
  """The entities that ride on it."""

  def at_rest(self, like: torch.Tensor) -> Values:
    zeros = torch.zeros_like(like)
    return {f"{self.name}_{part}": zeros.clone() for part in ("at", "to", "speed")}


def send(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  scenario: Scenario,
  name: str,
  to: torch.Tensor | float,
  speed: torch.Tensor | float,
) -> None:
  """Let the conveyor of this name go to `to` metres, at `speed`, for these robots."""
  layout = places(env).layouts[scenario.name]
  layout[f"{name}_to"][env_ids] = torch.as_tensor(to, device=env.device).float()
  layout[f"{name}_speed"][env_ids] = torch.as_tensor(speed, device=env.device).float()


def move_crates(
  env: ManagerBasedRlEnv,
  env_ids: None,
  scenario: Scenario,
  conveyors: tuple[Conveyor, ...],
  origin: Callable[[Values], tuple[torch.Tensor, torch.Tensor]],
) -> None:
  """Step event: every conveyor goes on, as far as it can get in one control step.

  `origin` tells from the layout where the station stands, from the robot's origin.
  """
  del env_ids
  here = places(env)
  robots, kept = here.in_scenario(scenario), here.layouts[scenario.name]
  layout = {name: value[robots] for name, value in kept.items()}
  for one in conveyors:
    now, goal = layout[f"{one.name}_at"], layout[f"{one.name}_to"]
    step = layout[f"{one.name}_speed"] * env.step_dt
    then = now + torch.clamp(goal - now, -step, step)
    carry(env, robots, one, origin(layout), layout, now, then)
    kept[f"{one.name}_at"][robots] = then


def carry(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  conveyor: Conveyor,
  origin: tuple[torch.Tensor, torch.Tensor],
  layout: Values,
  now: torch.Tensor,
  then: torch.Tensor,
) -> None:
  """Put the crates where they are `now`, with the speed that brings them to where they are
  `then` within a control step."""
  place, turn = origin
  place = place + env.scene.env_origins[env_ids]
  data, rows = env.sim.data, env_ids[:, None]
  for name, way in conveyor.crates.items():
    pose = [_in_world(place, turn, *way(layout, metres)) for metres in (now, then)]
    entity = env.scene[name]
    if entity.is_mocap:
      entity.write_mocap_pose_to_sim(torch.cat(pose[1], 1), env_ids)
      continue
    speed = (pose[1][0] - pose[0][0]) / env.step_dt
    spin = quat_box_minus(pose[1][1], pose[0][1]) / env.step_dt
    ids = entity.indexing
    data.qpos[rows, ids.free_joint_q_adr] = torch.cat(pose[0], 1)
    # MuJoCo has the spin of a free body in the body's own axes.
    spin = quat_apply_inverse(pose[0][1], spin)
    data.qvel[rows, ids.free_joint_v_adr] = torch.cat([speed, spin], 1)


def _in_world(
  origin: torch.Tensor, turn: torch.Tensor, place: torch.Tensor, quat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  return origin + quat_apply(turn, place), quat_mul(turn, quat)
