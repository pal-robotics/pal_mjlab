from mjlab.tasks.registry import register_mjlab_task

from pal_mjlab.rl.supermimic import SuperMimicRunner

from .env_cfgs import (
  pal_kangaroo_flat_supermimic_wbc_env_cfg,
  pal_kangaroo_grippers_flat_supermimic_wbc_env_cfg,
  pal_kangaroo_hands_flat_supermimic_wbc_env_cfg,
)
from .rl_cfg import pal_kangaroo_supermimic_wbc_runner_cfg

_ENV_CFG = pal_kangaroo_flat_supermimic_wbc_env_cfg()
register_mjlab_task(
  task_id="Mjlab-SuperMimic-WBC-Flat-Pal-Kangaroo",
  env_cfg=_ENV_CFG,
  play_env_cfg=pal_kangaroo_flat_supermimic_wbc_env_cfg(play=True),
  rl_cfg=pal_kangaroo_supermimic_wbc_runner_cfg(_ENV_CFG),
  runner_cls=SuperMimicRunner,
)

_GRIPPERS_ENV_CFG = pal_kangaroo_grippers_flat_supermimic_wbc_env_cfg()
register_mjlab_task(
  task_id="Mjlab-SuperMimic-WBC-Flat-Pal-Kangaroo-Grippers",
  env_cfg=_GRIPPERS_ENV_CFG,
  play_env_cfg=pal_kangaroo_grippers_flat_supermimic_wbc_env_cfg(play=True),
  rl_cfg=pal_kangaroo_supermimic_wbc_runner_cfg(_GRIPPERS_ENV_CFG),
  runner_cls=SuperMimicRunner,
)

_HANDS_ENV_CFG = pal_kangaroo_hands_flat_supermimic_wbc_env_cfg()
register_mjlab_task(
  task_id="Mjlab-SuperMimic-WBC-Flat-Pal-Kangaroo-Hands",
  env_cfg=_HANDS_ENV_CFG,
  play_env_cfg=pal_kangaroo_hands_flat_supermimic_wbc_env_cfg(play=True),
  rl_cfg=pal_kangaroo_supermimic_wbc_runner_cfg(_HANDS_ENV_CFG),
  runner_cls=SuperMimicRunner,
)
