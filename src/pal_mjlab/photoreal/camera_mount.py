"""Where a camera sits on the robot, and what it sees."""

from dataclasses import dataclass

import mujoco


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


# The colour camera of the upper front D435i, where kangaroo_description has it. The simple
# models have no torso_link of their own: it is part of pelvis_2_link.
TORSO_D435I = CameraMount(
  name="torso_front_up",
  body="robot/pelvis_2_link",
  pos=(0.12103, 0.0325, 0.4193),
  quat=(0.61237, 0.35355, -0.35355, -0.61237),
  fovy=42.5,
)
