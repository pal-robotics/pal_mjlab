"""Where a camera sits on the robot, and the light it needs in the scene."""

import math
from dataclasses import dataclass

import mujoco
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

MAIN_LIGHT = "room_main_light"
"""The light that stands for a room's window or lamp. The physics does not know it."""


@dataclass(frozen=True)
class CameraMount:
  name: str
  body: str
  """The body it is fixed to, by its full name in the scene."""
  pos: tuple[float, float, float]
  quat: tuple[float, float, float, float]
  """w, x, y, z of MuJoCo's camera axes: x right, y up, looking along -z."""
  fovy: float
  width: int = 212
  height: int = 120

  def add_to(self, spec: mujoco.MjSpec) -> None:
    spec.body(self.body).add_camera(
      name=self.name,
      pos=self.pos,
      quat=self.quat,
      fovy=self.fovy,
      resolution=[self.width, self.height],
    )
    if not any(light.name == MAIN_LIGHT for light in spec.lights):
      kind = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
      spec.worldbody.add_light(name=MAIN_LIGHT, type=kind, castshadow=True)


# The colour camera of the upper front D435i, where kangaroo_description has it. The simple
# models have no torso_link of their own: it is part of pelvis_2_link.
TORSO_D435I = CameraMount(
  name="torso_front_up",
  body="robot/pelvis_2_link",
  pos=(0.12103, 0.0325, 0.4193),
  quat=(0.61237, 0.35355, -0.35355, -0.61237),
  fovy=42.5,
)


def in_picture(
  points: torch.Tensor, quat: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
  """Whether the upper torso camera has these points in its picture, by geometry alone.

  `points`, `quat` and `pos` have as many rows. The last two are of the body that the camera
  is fixed to.
  """
  camera, eye = points.new_tensor(TORSO_D435I.quat), points.new_tensor(TORSO_D435I.pos)
  local = quat_apply_inverse(quat, points - pos) - eye
  x, y, z = quat_apply_inverse(camera.expand_as(quat), local).unbind(-1)
  high = math.tan(math.radians(TORSO_D435I.fovy / 2))
  wide = high * TORSO_D435I.width / TORSO_D435I.height
  return (z < 0) & (x.abs() < -z * wide) & (y.abs() < -z * high)
