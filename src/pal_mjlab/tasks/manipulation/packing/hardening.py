"""What a real robot does differently from ours, drawn anew for every robot of a training."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from mjlab.envs.mdp import dr, push_by_setting_velocity
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from pal_mjlab.photoreal.randomize import VARIED, PhotorealRanges
from pal_mjlab.tasks.manipulation.scenarios.scenario import Scenario

Range = tuple[float, float]


@dataclass(frozen=True)
class Hardening:
  """Each is drawn evenly."""

  stiffness: Range = (0.8, 1.2)
  """Times what the whole-body controller expects, for every motor but the grippers'."""
  damping: Range = (0.8, 1.2)
  """The same."""
  box_friction: Range = (0.2, 1.0)
  """Between the box and a table. In a test with 0.3, where the policy had only known 1.0,
  it packed 74 % instead of 91 %: the box slid away from the hand."""
  push: float = 0.3
  """m/s and rad/s that a push adds at most, forwards, sideways and turning."""
  push_every: Range = (1.5, 3.0)
  """Seconds from one push to the next."""
  image_delay: Range = (0.0, 0.2)
  """Seconds from an image to the policy, drawn for every episode. It begins at none, which a
  very fast camera comes close to, so that the policy does not come to rely on a delay. At
  worst it is a ROS driver, where about 120 ms were reported for a D435, and the encoder on a
  processor, 66 ms on an Intel Core 7 240H. Not measured on the robot."""
  image_delay_spread: float = 0.02
  """How much later or earlier each image comes in. Twice the standard deviation of a network
  that sees, which is 7 to 9 ms on the robot of Imai et al., 2021."""


def hardening_events(
  ranges: Hardening, scenarios: Sequence[Scenario]
) -> dict[str, EventTermCfg]:
  # MuJoCo takes the greater of the two frictions, and surfaces have 1.0 by themselves.
  lowest = (ranges.box_friction[0], ranges.box_friction[0])
  surfaces = {
    f"{entity}_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "ranges": lowest,
        "asset_cfg": SceneEntityCfg(entity, geom_names=geoms),
      },
    )
    for scenario in scenarios
    for entity, geoms in scenario.surfaces.items()
  }
  motors = SceneEntityCfg("robot", actuator_names=("(?!gripper_).*",))
  push = (-ranges.push, ranges.push)
  return {
    "motors": EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "kp_range": ranges.stiffness,
        "kd_range": ranges.damping,
        "asset_cfg": motors,
      },
    ),
    "box_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={"ranges": ranges.box_friction, "asset_cfg": SceneEntityCfg("box")},
    ),
    **surfaces,
    "push": EventTermCfg(
      func=push_by_setting_velocity,
      mode="interval",
      interval_range_s=ranges.push_every,
      params={"velocity_range": {"x": push, "y": push, "yaw": push}},
    ),
  }


HARDER_LOOK: PhotorealRanges = replace(
  VARIED,
  light_strength=(0.25, 4.0),
  exposure_bias=(-1.0, 1.0),
  white_balance=(3500.0, 7500.0),
  shot_noise=(0.0, 0.0012),
  read_noise=(0.0, 0.004),
  blur=(0.3, 1.0),
  camera_shift=(-0.02, 0.02),
  camera_turn=(-3.5, 3.5),
)
"""Further than we expect of the real camera, its place on the robot and the light."""
