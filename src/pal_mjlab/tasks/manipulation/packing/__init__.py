"""Kangaroo puts a small box into a crate. Each scenario of the library that has both gets its
tasks here, and all of them together."""

from mjlab.tasks.registry import register_mjlab_task

from pal_mjlab.tasks.manipulation.packing.env_cfg import (
  packing_camera_env_cfg,
  packing_env_cfg,
)
from pal_mjlab.tasks.manipulation.packing.rl_cfg import (
  packing_camera_ppo_cfg,
  packing_state_ppo_cfg,
)
from pal_mjlab.tasks.manipulation.rl.image_ppo import ImageRunner
from pal_mjlab.tasks.manipulation.rl.runner import TargetRunner
from pal_mjlab.tasks.manipulation.scenarios import LIBRARY


def task_name(view: str, title: str = "") -> str:
  """`view` is "State", with the true state, or "Camera"."""
  return "-".join(
    part for part in ("Mjlab-Packing", title, view, "Pal-Kangaroo") if part
  )


TASK = task_name("State")
CAMERA_TASK = task_name("Camera")
"""At the table, which has no title."""

EVERYWHERE = "Library"
"""The title of the tasks in which all scenarios share the robots."""

for _title, _scenarios in (
  *((one.title, (one,)) for one in LIBRARY),
  (EVERYWHERE, LIBRARY),
):
  register_mjlab_task(
    task_id=task_name("State", _title),
    env_cfg=packing_env_cfg(_scenarios),
    play_env_cfg=packing_env_cfg(_scenarios, play=True),
    rl_cfg=packing_state_ppo_cfg(),
    runner_cls=TargetRunner,
  )
  register_mjlab_task(
    task_id=task_name("Camera", _title),
    env_cfg=packing_camera_env_cfg(_scenarios),
    play_env_cfg=packing_camera_env_cfg(_scenarios, play=True),
    rl_cfg=packing_camera_ppo_cfg(),
    runner_cls=ImageRunner,
  )
