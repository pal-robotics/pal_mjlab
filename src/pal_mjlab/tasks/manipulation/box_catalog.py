"""Every box of the manipulation tasks, by name, for `EntityCfg(spec_fn=BOXES[name])`."""

from collections.abc import Callable
from functools import partial

import mujoco

from pal_mjlab.tasks.manipulation.eurobox.shape import DESIGNS, HEIGHTS
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_spec

BOXES: dict[str, Callable[[], mujoco.MjSpec]] = {
  f"eurobox_{design}_{round(1000 * height)}": partial(eurobox_spec, height, design)
  for design in DESIGNS
  for height in HEIGHTS
}
"""We have a ribbed one. The number is the height in millimetres."""
