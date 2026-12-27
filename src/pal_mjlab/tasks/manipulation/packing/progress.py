"""How far the box is on its way into the crate, what that is worth, and when it is over."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, yaw_quat

from pal_mjlab.photoreal.camera_mount import TORSO_D435I, in_picture
from pal_mjlab.tasks.manipulation.eurobox.shape import FLOOR, INNER_LENGTH, INNER_WIDTH
from pal_mjlab.tasks.manipulation.packing.scene import (
  arm_force,
  crate_height,
  crate_pose,
)
from pal_mjlab.tasks.manipulation.scenarios.places import facts, places

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

IN_VIEW_WEIGHT = 0.1
"""Less than what any later stage adds, so that looking never beats going on."""

HANDS = ("gripper_left_grasping_link", "gripper_right_grasping_link")
_CLEAR = 0.08
"""Metres over the rim, where a box can pass."""
_FULL_GRIP = 150.0
"""Newtons. A closed gripper presses with about 130 on a box, and with up to 150."""
_STANDS = math.cos(math.radians(20))
_LIES = math.cos(math.radians(60))


def _in_crate(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 3) the box's centre in the axes of the crate, from the middle of its underside."""
  crate = crate_pose(env)
  way = env.scene["box"].data.root_link_pos_w - crate[:, :3]
  return quat_apply_inverse(crate[:, 3:], way)


def _over_table(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The same as if the crate stood upright where it is, so that tipping it brings no box
  nearer."""
  crate = crate_pose(env)
  way = env.scene["box"].data.root_link_pos_w - crate[:, :3]
  return quat_apply_inverse(yaw_quat(crate[:, 3:]), way)


def _uprightness(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Cosine of the angle between the crate's axis and the vertical."""
  return matrix_from_quat(crate_pose(env)[:, 3:])[:, 2, 2]


def _beside_opening(place: torch.Tensor) -> torch.Tensor:
  """Metres from the crate's opening, seen from above. 0 over it."""
  half = place.new_tensor([INNER_LENGTH / 2, INNER_WIDTH / 2])
  return (place[:, :2].abs() - half).clamp(min=0).norm(dim=1)


def _half_height(env: ManagerBasedRlEnv, up: torch.Tensor) -> torch.Tensor:
  """Metres from the box's centre to its highest and lowest point along `up`, (n, 3)."""
  axes = matrix_from_quat(env.scene["box"].data.root_link_quat_w).mT
  share = (axes @ up[..., None])[..., 0].abs()
  return (share * facts(env)["box_half"]).sum(1)


def lifted(env: ManagerBasedRlEnv) -> torch.Tensor:
  """All of the box is more than 5 cm over the table's top."""
  place = env.scene["box"].data.root_link_pos_w - env.scene.env_origins
  lowest = place[:, 2] - _half_height(env, place.new_tensor([[0, 0, 1.0]]))
  return lowest > facts(env)["crate_stands_at"] + 0.05


def over_crate(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The box's centre is over the opening and over the rim."""
  place = _over_table(env)
  return (_beside_opening(place) == 0) & (place[:, 2] > crate_height(env))


def inside(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Between the walls, over the floor, and a quarter of its height under the rim of a
  crate that stands. Else one that is turned over on the box would count."""
  place, up = _in_crate(env), matrix_from_quat(crate_pose(env)[:, 3:])[:, :, 2]
  under_rim = place[:, 2] <= crate_height(env) - _half_height(env, up) / 2
  between = (_beside_opening(place) == 0) & (place[:, 2] > FLOOR) & under_rim
  return between & (_uprightness(env) > _STANDS)


def way_in(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Metres left on the shortest way over the rim: up, across and down to it."""
  place, rim = _over_table(env), crate_height(env)
  up, beside, clear = place[:, 2], _beside_opening(place), rim + _CLEAR
  around = (clear - up).clamp(min=0) + beside + torch.maximum(up, clear) - rim
  over = (beside == 0) & (up > 0)  # and not under a crate that is tipped
  return torch.where(over, (up - rim).clamp(min=0), around)


def hand_distance(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Metres from the box's centre to the nearer hand."""
  robot = env.scene["robot"]
  hands = robot.data.body_link_pos_w[:, robot.find_bodies(HANDS)[0]]
  return (hands - env.scene["box"].data.root_link_pos_w[:, None]).norm(dim=2).amin(1)


def touched(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Whether a gripper touches the box."""
  return (env.scene["box_in_hand"].data.found > 0).any(1)


def grip(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Newtons with which the strongest finger presses on the box, over the last control
  step."""
  forces = env.scene["grip_on_box"].data.force_history  # (n, fingers, physics steps, 3)
  return forces.norm(dim=-1).mean(-1).amax(1)


def held(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Whether both fingers of a gripper press on the box."""
  forces = env.scene["grip_on_box"].data.force_history.norm(dim=-1).mean(-1)
  return (forces.unflatten(1, (len(HANDS), 2)) > 0).all(2).any(1)


def done(env: ManagerBasedRlEnv) -> torch.Tensor:
  return inside(env) & ~touched(env)


def reach(env: ManagerBasedRlEnv) -> torch.Tensor:
  """0 to 1. It stays at 1 once the box is inside, so that letting go costs nothing.

  Half of it is wide, half is narrow. At a start the nearer hand is 60 cm away, where a
  width of 20 cm pays 0.005 and one of 50 cm 0.17. In the last 5 cm the wide half hardly
  changes, and there it is decided whether the box is between the fingers.
  """
  distance = hand_distance(env)
  far = torch.tanh(distance / 0.5) + torch.tanh(distance / 0.1)
  return torch.where(inside(env), 1.0, 1 - far / 2)


def bring(env: ManagerBasedRlEnv) -> torch.Tensor:
  """0 to 1. Unlike a bell it still grows 60 cm away, where the box is first lifted."""
  return 1 - torch.tanh(way_in(env) / 0.5)


def letting_go(env: ManagerBasedRlEnv) -> torch.Tensor:
  """0 to 1, for a box inside: 1 if no gripper touches it, and up to a half for a loose
  grip.

  Opening takes about 25 steps in a row until the box is free. If only the last one paid, a
  policy that has learned to hold on would hardly ever find it. The other half is for
  letting go altogether, or a hand that only touches the box would earn as much.
  """
  loose = 0.5 * (1 - grip(env) / _FULL_GRIP).clamp(0, 1)
  return inside(env) * torch.where(touched(env), loose, 1.0)


def packing_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  """0 to 4."""
  return reach(env) * (1 + bring(env)) + 2 * letting_go(env)


def in_picture_now(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Whether the box's centre is in the camera's picture.

  There need not be a camera, and what covers the box does not count.
  """
  robot = env.scene["robot"]
  torso = robot.find_bodies(TORSO_D435I.body.removeprefix("robot/"))[0][0]
  quat, pos = (
    robot.data.body_link_quat_w[:, torso],
    robot.data.body_link_pos_w[:, torso],
  )
  return in_picture(env.scene["box"].data.root_link_pos_w, quat, pos)


def in_view(env: ManagerBasedRlEnv) -> torch.Tensor:
  """1 if the box is inside or in the camera's picture, else 0."""
  return (in_picture_now(env) | inside(env)).float()


def hard_contact(env: ManagerBasedRlEnv, limit: float = 100.0) -> torch.Tensor:
  """How many arms press on furniture or a crate with more than this, in newtons."""
  return (arm_force(env) > limit).sum(1).float()


def crate_push(env: ManagerBasedRlEnv, full: float = 100.0) -> torch.Tensor:
  """0 to 2: how hard each arm presses on a crate, as a share of `full`, in newtons."""
  return (arm_force(env, places(env).crates) / full).clamp(max=1).sum(1)


def loose_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """How fast the box moves while no gripper holds it, in m/s.

  Over an episode this adds up to the metres that it is pushed, falls and flies.
  """
  speed = env.scene["box"].data.root_link_vel_w[:, :3].norm(dim=1)
  return torch.where(held(env), 0.0, speed)


STAGES = ("touched", "lifted", "over_crate", "inside", "done")
"""What a box goes through on its way, in this order."""


def stages(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 5) which of `STAGES` are true now."""
  within, held = inside(env), touched(env)
  return torch.stack([held, lifted(env), over_crate(env), within, within & ~held], 1)


def fallen(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Tilted by more than 60 degrees, or the base under 0.5 m."""
  data = env.scene["robot"].data
  height = (data.root_link_pos_w - env.scene.env_origins)[:, 2]
  return (data.projected_gravity_b[:, 2] > -0.5) | (height < 0.5)


def box_lost(env: ManagerBasedRlEnv) -> torch.Tensor:
  """More than 10 cm under the table's top."""
  height = (env.scene["box"].data.root_link_pos_w - env.scene.env_origins)[:, 2]
  return height < facts(env)["crate_stands_at"] - 0.1


def crate_lost(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Tipped by more than 60 degrees, or more than 10 cm under the table's top."""
  height = (crate_pose(env)[:, :3] - env.scene.env_origins)[:, 2]
  too_low = height < facts(env)["crate_stands_at"] - 0.1
  return (_uprightness(env) < _LIES) | too_low


class packed:
  """The box is done for a second without a break.

  To be used with `time_out=True`: the reward to come still counts then. As a plain ending
  it would teach the policy not to finish.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv) -> None:
    del cfg
    self._needed = round(1 / env.step_dt)
    self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    self._steps = torch.where(done(env), self._steps + 1, 0)
    return self._steps >= self._needed

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._steps[slice(None) if env_ids is None else env_ids] = 0
