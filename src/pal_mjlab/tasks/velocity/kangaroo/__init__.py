from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  pal_kangaroo_flat_env_cfg,
  pal_kangaroo_grippers_flat_env_cfg,
  pal_kangaroo_hands_flat_env_cfg,
  pal_kangaroo_lower_body_flat_env_cfg,
  pal_kangaroo_lower_body_rough_env_cfg,
  pal_kangaroo_rough_env_cfg,
  pal_kangaroo_run_env_cfg,
  pal_kangaroo_walk_carry_env_cfg,
  pal_kangaroo_walk_carry_grippers_env_cfg,
  pal_kangaroo_walk_env_cfg,
  # pal_kangaroo_stairs_rough_env_cfg,
  # pal_kangaroo_grippers_rough_env_cfg,
  # pal_kangaroo_hands_rough_env_cfg,
)
from .rl_cfg import (
  pal_kangaroo_ppo_runner_cfg,
  pal_kangaroo_run_ppo_runner_cfg,
  pal_kangaroo_walk_carry_ppo_runner_cfg,
  pal_kangaroo_walk_ppo_runner_cfg,
)

### FLAT TERRAIN

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Pal-Kangaroo",
  env_cfg=pal_kangaroo_flat_env_cfg(),
  play_env_cfg=pal_kangaroo_flat_env_cfg(play=True),
  rl_cfg=pal_kangaroo_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Pal-Kangaroo-Lower-Body",
  env_cfg=pal_kangaroo_lower_body_flat_env_cfg(),
  play_env_cfg=pal_kangaroo_lower_body_flat_env_cfg(play=True),
  rl_cfg=pal_kangaroo_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Pal-Kangaroo-Hands",
  env_cfg=pal_kangaroo_hands_flat_env_cfg(),
  play_env_cfg=pal_kangaroo_hands_flat_env_cfg(play=True),
  rl_cfg=pal_kangaroo_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Pal-Kangaroo-Grippers",
  env_cfg=pal_kangaroo_grippers_flat_env_cfg(),
  play_env_cfg=pal_kangaroo_grippers_flat_env_cfg(play=True),
  rl_cfg=pal_kangaroo_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

### ROUGH TERRAIN (Obstacles and stairs)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Pal-Kangaroo",
  env_cfg=pal_kangaroo_rough_env_cfg(),
  play_env_cfg=pal_kangaroo_rough_env_cfg(play=True),
  rl_cfg=pal_kangaroo_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Pal-Kangaroo-Lower-Body",
  env_cfg=pal_kangaroo_lower_body_rough_env_cfg(),
  play_env_cfg=pal_kangaroo_lower_body_rough_env_cfg(play=True),
  rl_cfg=pal_kangaroo_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Run-Pal-Kangaroo",
  env_cfg=pal_kangaroo_run_env_cfg(),
  play_env_cfg=pal_kangaroo_run_env_cfg(play=True),
  rl_cfg=pal_kangaroo_run_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Walk-Pal-Kangaroo",
  env_cfg=pal_kangaroo_walk_env_cfg(),
  play_env_cfg=pal_kangaroo_walk_env_cfg(play=True),
  rl_cfg=pal_kangaroo_walk_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Walk-Carry-Pal-Kangaroo",
  env_cfg=pal_kangaroo_walk_carry_env_cfg(),
  play_env_cfg=pal_kangaroo_walk_carry_env_cfg(play=True),
  rl_cfg=pal_kangaroo_walk_carry_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Walk-Carry-Pal-Kangaroo-Grippers",
  env_cfg=pal_kangaroo_walk_carry_grippers_env_cfg(),
  play_env_cfg=pal_kangaroo_walk_carry_grippers_env_cfg(play=True),
  rl_cfg=pal_kangaroo_walk_carry_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# register_mjlab_task(
#   task_id="Mjlab-Velocity-Stairs-Pal-Kangaroo",
#   env_cfg=pal_kangaroo_stairs_rough_env_cfg(),
#   play_env_cfg=pal_kangaroo_stairs_rough_env_cfg(play=True),
#   rl_cfg=pal_kangaroo_ppo_runner_cfg(),
#   runner_cls=VelocityOnPolicyRunner,
# )

# register_mjlab_task(
#   task_id="Mjlab-Velocity-Rough-Pal-Kangaroo-Hands",
#   env_cfg=pal_kangaroo_hands_rough_env_cfg(),
#   play_env_cfg=pal_kangaroo_hands_rough_env_cfg(play=True),
#   rl_cfg=pal_kangaroo_ppo_runner_cfg(),
#   runner_cls=VelocityOnPolicyRunner,
# )

# register_mjlab_task(
#   task_id="Mjlab-Velocity-Rough-Pal-Kangaroo-Grippers",
#   env_cfg=pal_kangaroo_grippers_rough_env_cfg(),
#   play_env_cfg=pal_kangaroo_grippers_rough_env_cfg(play=True),
#   rl_cfg=pal_kangaroo_ppo_runner_cfg(),
#   runner_cls=VelocityOnPolicyRunner,
# )
