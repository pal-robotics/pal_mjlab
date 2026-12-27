"""What the packing task needs of a scenario, and what tells it of contacts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, SensorCfg
from mjlab.sim import SimulationCfg

from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import grasping_solver_cfg
from pal_mjlab.tasks.manipulation.scenarios.places import facts, places
from pal_mjlab.tasks.manipulation.scenarios.scenario import Scenario
from pal_mjlab.tasks.manipulation.scenarios.scene import scene_cfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

NEEDS = ("box_half", "box_mass", "crate", "crate_stands_at")
"""The facts that a scenario has to offer for this task: a box to be packed, which is its entity
"box", and the crate that it belongs into. What is far below that crate has fallen down."""

_FINGERS = tuple(
  f"gripper_{side}_base_finger_{finger}_link"
  for side in ("left", "right")
  for finger in ("left", "right")
)


def packing_scene_cfg(
  num_envs: int, scenarios: Sequence[Scenario], sensors: tuple[SensorCfg, ...] = ()
) -> SceneCfg:
  """The scenarios with sensors for contacts.

  These are `box_in_hand`, (n, 2) for the left and the right gripper, `grip_on_box` with the
  force of each of their four fingers, and `arm_on_<entity>` for furniture and crates, which
  `arm_force` sums up.
  """
  for scenario in scenarios:
    missing = [name for name in NEEDS if name not in scenario.offers]
    if missing:
      raise ValueError(
        f"nothing can be packed in {scenario.name}: it does not tell {', '.join(missing)}"
      )
  return scene_cfg(num_envs, scenarios, (*_contact_sensors(scenarios), *sensors))


def _contact_sensors(scenarios: Sequence[Scenario]) -> list[SensorCfg]:
  grippers = ContactMatch(
    "subtree", ("gripper_left_base_link", "gripper_right_base_link"), "robot"
  )
  arms = ContactMatch("subtree", ("arm_left_1_link", "arm_right_1_link"), "robot")
  contacts: list[SensorCfg] = [
    ContactSensorCfg(
      name="box_in_hand",
      primary=grippers,
      secondary=ContactMatch("body", "box", "box"),
      fields=("found",),
    ),
    # By finger, because the forces of two that hold it cancel out.
    ContactSensorCfg(
      name="grip_on_box",
      primary=ContactMatch("subtree", _FINGERS, "robot"),
      secondary=ContactMatch("body", "box", "box"),
      fields=("force",),
      reduce="netforce",
      history_length=4,
    ),
  ]
  for scenario in scenarios:
    for name, body in (
      scenario.furniture | dict.fromkeys(scenario.crates, "eurobox")
    ).items():
      contacts.append(
        ContactSensorCfg(
          name=f"arm_on_{name}",
          primary=arms,
          secondary=ContactMatch("body", body, name),
          fields=("force",),
          reduce="netforce",
          history_length=4,
        )
      )
  return contacts


def packing_sim_cfg() -> SimulationCfg:
  """Physics at 5 ms steps. With arms that move at random, no robot had more than 52
  contacts and 206 rows of constraints. All robots share the room for contacts, and have 27
  on average."""
  return SimulationCfg(nconmax=80, njmax=400, mujoco=grasping_solver_cfg())


def arm_force(env: ManagerBasedRlEnv, on: Sequence[str] | None = None) -> torch.Tensor:
  """(n, 2) newtons between the left and the right arm with its gripper and these entities, or
  all furniture and crates: the strongest of the last control step."""
  if on is None:
    here = places(env)
    on = (*(name for one in here.scenarios for name in one.furniture), *here.crates)
  forces = [env.scene[f"arm_on_{name}"].data.force_history for name in on]
  return torch.stack(forces).norm(dim=-1).amax(dim=(0, 3))


def crate_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 7) of the crate that is the goal, in the world: the middle of its underside."""
  poses = [env.scene[name].data.root_link_pose_w for name in places(env).crates]
  used = facts(env)["crate"]
  return torch.stack(poses, 1)[torch.arange(len(used), device=used.device), used]


def crate_height(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n,) metres from the underside to the rim of the crate that is the goal."""
  return places(env).crate_heights[facts(env)["crate"]]
