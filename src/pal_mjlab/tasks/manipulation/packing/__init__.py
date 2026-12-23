"""Kangaroo puts a small box into a crate."""

from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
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

TASK = "Mjlab-Packing-State-Pal-Kangaroo"
CAMERA_TASK = "Mjlab-Packing-Camera-Pal-Kangaroo"

register_mjlab_task(
  task_id=TASK,
  env_cfg=packing_env_cfg(),
  play_env_cfg=packing_env_cfg(play=True),
  rl_cfg=packing_state_ppo_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id=CAMERA_TASK,
  env_cfg=packing_camera_env_cfg(),
  play_env_cfg=packing_camera_env_cfg(play=True),
  rl_cfg=packing_camera_ppo_cfg(),
  runner_cls=ImageRunner,
)
