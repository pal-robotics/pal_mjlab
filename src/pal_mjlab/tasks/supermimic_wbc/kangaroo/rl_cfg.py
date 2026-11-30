"""SuperMimic runner configuration for the Kangaroo WBC task."""

from pal_mjlab.rl.supermimic import SuperMimicRunnerCfg
from pal_mjlab.rl.supermimic.names import SuperMimicEnvCfg
from pal_mjlab.rl.supermimic.supermimic import CriticUpdateCfg, PolicyUpdateCfg, SuperMimicCfg

TARGET_CRITIC_UPDATE = 0.05
"""Polyak rate of the target critic the λ-returns bootstrap from (the velocity task's)."""


def max_return(env_cfg: SuperMimicEnvCfg, gamma: float) -> float:
  """The largest return the env's rewards allow: every positive term at its maximum, 1
  (they are exp kernels), each step, forever. The sum of the positive weights, times dt
  when the rewards are scaled by it, over 1 / (1 - gamma) steps.

  Read from the env config when the runner config is built: a positive weight overridden
  on the command line also needs ``--agent.algorithm.critic.max-return``."""
  per_step = sum(max(t.weight, 0.0) for t in env_cfg.rewards.values() if t is not None)
  if env_cfg.scale_rewards_by_dt:
    per_step *= env_cfg.sim.mujoco.timestep * env_cfg.decimation
  return per_step / (1.0 - gamma)


def pal_kangaroo_supermimic_wbc_runner_cfg(
  env_cfg: SuperMimicEnvCfg,
) -> SuperMimicRunnerCfg:
  """The paper's hyperparameters (the defaults of ``rl/supermimic``), with the velocity
  task's critic fix: a target critic and the values bounded by the largest return.
  Without them, the velocity task's critic inflated its own bootstrapped targets."""
  policy = PolicyUpdateCfg()
  return SuperMimicRunnerCfg(
    experiment_name="kangaroo_supermimic_wbc",
    logger="tensorboard",
    max_iterations=320_000,
    save_interval=2000,
    obs_groups={"actor": ("goal", "proprio"), "critic": ("critic",)},
    algorithm=SuperMimicCfg(
      policy=policy,
      critic=CriticUpdateCfg(
        target_update=TARGET_CRITIC_UPDATE,
        max_return=max_return(env_cfg, policy.gamma),
      ),
    ),
  )
