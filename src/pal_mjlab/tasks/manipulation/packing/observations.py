"""What a packing policy observes, one function for each quantity, (n, ...) each.

Places are in metres from the robot's base, in axes that turn with its heading and stay
level: ahead, to the left, up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  matrix_from_quat,
  quat_apply_inverse,
  yaw_quat,
)

from pal_mjlab.tasks.manipulation.packing.progress import (
  HANDS,
  in_picture_now,
  way_in,
)
from pal_mjlab.tasks.manipulation.packing.scene import crate_height, crate_pose
from pal_mjlab.tasks.manipulation.scenarios.places import facts

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _seen_level(env: ManagerBasedRlEnv, vectors: torch.Tensor) -> torch.Tensor:
  """Vectors of the world, (n, ..., 3), in the robot's level axes."""
  heading = yaw_quat(env.scene["robot"].data.root_link_quat_w)
  for _ in range(vectors.dim() - 2):
    heading = heading[:, None]
  return quat_apply_inverse(heading.expand(*vectors.shape[:-1], 4), vectors)


def _from_base(env: ManagerBasedRlEnv, places: torch.Tensor) -> torch.Tensor:
  """Places in the world, (n, ..., 3), from the robot's base."""
  base = env.scene["robot"].data.root_link_pos_w
  return _seen_level(env, places - base.view(-1, *[1] * (places.dim() - 2), 3))


def gripper_openings(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 2) metres, left and right."""
  robot = env.scene["robot"]
  names = ("gripper_left_finger_joint", "gripper_right_finger_joint")
  return robot.data.joint_pos[:, robot.find_joints(names, preserve_order=True)[0]]


def box_place(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _from_base(env, env.scene["box"].data.root_link_pos_w)


def box_axes(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 6) the directions of its long side and of its second one."""
  axes = matrix_from_quat(env.scene["box"].data.root_link_quat_w).mT[:, :2]
  return _seen_level(env, axes).flatten(1)


def box_turn(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 2) for a box that lies flat, cosine and sine of twice the angle of its long side,
  which looks the same from both ends. The more it stands on end, the closer to 0."""
  x, y = box_axes(env)[:, :2].unbind(1)
  return torch.stack([x * x - y * y, 2 * x * y], 1)


def box_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 6) m/s and rad/s."""
  speeds = env.scene["box"].data.root_link_vel_w.unflatten(1, (2, 3))
  return _seen_level(env, speeds).flatten(1)


def box_size(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 3) metres."""
  return 2 * facts(env)["box_half"]


def box_mass(env: ManagerBasedRlEnv) -> torch.Tensor:
  return facts(env)["box_mass"][:, None]


def _hands(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """Where the left and the right hand are in the world, (n, 2, 3), and their axes as
  rows, (n, 2, 3, 3): the direction of the fingers, that of closing, and the third."""
  robot = env.scene["robot"]
  hands = robot.find_bodies(HANDS, preserve_order=True)[0]
  axes = matrix_from_quat(robot.data.body_link_quat_w[:, hands]).mT
  return robot.data.body_link_pos_w[:, hands], axes


def hands_place(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 6) the left and the right hand. A robot knows it from its joints and its tilt."""
  return _from_base(env, _hands(env)[0]).flatten(1)


def hands_axes(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 12) for each hand where its fingers point, and in which direction they close."""
  return _seen_level(env, _hands(env)[1][:, :, :2]).flatten(1)


def hands_to_box(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 6) the way from the left and from the right hand to the box's centre."""
  ways = env.scene["box"].data.root_link_pos_w[:, None] - _hands(env)[0]
  return _seen_level(env, ways).flatten(1)


def box_in_hands(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 18) for each hand the box's centre and the directions of its long and of its
  second side, in the axes of the hand. It is the same wherever robot and arm are."""
  places, axes = _hands(env)
  box = env.scene["box"].data
  way = box.root_link_pos_w[:, None] - places
  sides = matrix_from_quat(box.root_link_quat_w).mT[:, None, :2].expand(-1, 2, 2, 3)
  told = torch.cat([way[:, :, None], sides], 2) @ axes.mT
  return told.flatten(1)


def hands_on_box(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 2) 1 where the left and the right gripper touch the box."""
  return (env.scene["box_in_hand"].data.found > 0).float()


def crate_place(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The middle of its underside."""
  return _from_base(env, crate_pose(env)[:, :3])


def crate_turn(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 2) cosine and sine of twice its angle, as it looks the same from both ends."""
  own = euler_xyz_from_quat(env.scene["robot"].data.root_link_quat_w)[2]
  angle = 2 * (euler_xyz_from_quat(crate_pose(env)[:, 3:])[2] - own)
  return torch.stack([angle.cos(), angle.sin()], 1)


def crate_size(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Its height. The rest is the same for all."""
  return crate_height(env)[:, None]


def table_place(env: ManagerBasedRlEnv) -> torch.Tensor:
  """How high its top is over the robot's base."""
  base = env.scene["robot"].data.root_link_pos_w - env.scene.env_origins
  return (facts(env)["crate_stands_at"] - base[:, 2])[:, None]


def way_left(env: ManagerBasedRlEnv) -> torch.Tensor:
  return way_in(env)[:, None]


def where(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 10) what a policy that sees images is also asked for while it trains: the places of
  box and crate, and how the crate and the box are turned, a tenth of it to be of the size
  of the others."""
  turns = torch.cat([crate_turn(env), box_turn(env)], 1)
  return torch.cat([box_place(env), crate_place(env), 0.1 * turns], 1)


def box_in_picture(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(n, 1) only for the log: how well the network sees shows in boxes that can be seen."""
  return in_picture_now(env)[:, None]
