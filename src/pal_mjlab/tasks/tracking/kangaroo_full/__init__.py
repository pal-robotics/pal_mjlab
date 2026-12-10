"""PAL Kangaroo full-model configurations."""

from mjlab.tasks.registry import register_mjlab_task

from pal_mjlab.tasks.tracking.kangaroo.rl_cfg import (
  pal_kangaroo_tracking_ppo_runner_cfg,
)

from .env_cfgs import pal_kangaroo_full_flat_env_cfg

register_mjlab_task(
  task_id="Mjlab-Flat-Pal-Kangaroo-Full",
  env_cfg=pal_kangaroo_full_flat_env_cfg(),
  play_env_cfg=pal_kangaroo_full_flat_env_cfg(play=True),
  rl_cfg=pal_kangaroo_tracking_ppo_runner_cfg(),
)
