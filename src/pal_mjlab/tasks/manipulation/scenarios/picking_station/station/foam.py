"""The foam mat on the platform, by how far a sole sinks into it.

Its value is the sink of one of Kangaroo's soles under 40 kg, as supermimic has it for
soft floors. The mat is an even bed of springs, and every contact point of the sole one
spring.

MuJoCo makes a contact as stiff as what touches it is heavy. So the same numbers are a
softer mat for a light foot than for a heavy plate, and they have to be made for the one
that will stand on it: see `Sole`.
"""

from typing import NamedTuple

import numpy as np

LOAD = 40.0
"""Kilograms on one sole, for which the sink is given."""
DEEPEST = 0.006
"""Metres. Past this, a foot with the whole robot on it sinks about 10 mm, and the
capsule of its ankle, which is rigid, touches the floor."""
_GRAVITY = 9.81


class Sole(NamedTuple):
  """What stands on the mat."""

  points: int
  """How many contacts it has when it is flat on the floor."""
  inverse_weight: float
  """Of its body, 1/kg: the first `body_invweight0` in the compiled model."""


KANGAROO = Sole(points=12, inverse_weight=0.186)
"""Two ends of six capsules. From `pal_mjlab`'s Kangaroo with moving grippers."""


def foam_contact(
  sink: float | np.ndarray,
  sole: Sole = KANGAROO,
  timestep: float = 0.005,
  damping_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
  """`solref` (..., 2) and `solimp` (..., 5) for the geom that is the floor.

  They only count if that geom has a higher priority than the feet, which bring their
  own.

  Args:
    sink: metres, one or many.
    timestep: of the physics, seconds. The contact is made to be stable at it.
    damping_ratio: with 40 kg on the sole. 1 comes to rest without swinging.
  """
  sink = np.asarray(sink, float)
  if np.any(sink <= 0) or np.any(sink > DEEPEST + 1e-6):  # single precision rounds
    raise ValueError(f"a sole sinks in by 0 to {DEEPEST} m here, not {sink}")
  stiffness = LOAD * _GRAVITY / sink  # N/m, of the whole sole
  damping = 2 * damping_ratio * np.sqrt(stiffness * LOAD)
  share = sole.inverse_weight / sole.points
  # An impedance with which the spring is stable at this timestep, and the damping takes
  # no more than the sole's speed in one step.
  q = stiffness * share * timestep**2 / 0.3
  p = damping * share * timestep
  d = np.maximum((np.sqrt(q * q + 4 * q) - q) / 2, p / (1 + p))
  solref = np.stack([-stiffness * share * (1 - d), -damping * share * (1 - d)], -1)
  rest = (np.full_like(d, value) for value in (0.001, 0.5, 2.0))
  return solref, np.stack([d, d, *rest], -1)
