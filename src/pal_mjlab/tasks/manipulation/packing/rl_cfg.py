"""PPO for the packing task: with the true state, as in mjlab's cube task, and from images."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from pal_mjlab.tasks.manipulation.rl.bounded_commands import BoundedCommands
from pal_mjlab.tasks.manipulation.rl.image_ppo import (
  ImageModelCfg,
  ImagePolicyCfg,
  ImagePpoCfg,
)

WITHIN_LIMITS = {
  "class_name": f"{BoundedCommands.__module__}:{BoundedCommands.__name__}",
  "init_std": 0.3,
}
"""Commands from -1 to 1, which is all that our actions take.

With a Gaussian, half of the arms' and 70 % of the grippers' commands lay beyond that after
400 updates, where no noise reaches the robot, and the grippers stayed closed for good.

A script that closes the hand around a box on the table and raises it, and that corrects
its drift, lifts as many boxes with a noise of 0.3 as with none, at 1 rad/s.
"""


def packing_state_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    obs_groups={"actor": ("own", "state"), "critic": ("critic",)},
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg=dict(WITHIN_LIMITS),
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      entropy_coef=0.002,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="packing_state",
    logger="tensorboard",
    upload_model=False,
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=20_000,
  )


def packing_camera_ppo_cfg() -> ImagePolicyCfg:
  true_state = packing_state_ppo_cfg().algorithm
  return ImagePolicyCfg(
    actor=ImageModelCfg(distribution_cfg=dict(WITHIN_LIMITS)),
    algorithm=ImagePpoCfg(
      gamma=true_state.gamma,
      lam=true_state.lam,
      entropy_coef=true_state.entropy_coef,
      where_points={"box": 0, "crate": 3},
      where_turns={"crate": 6, "box": 8},
      where_in_view={"box": 0},
      seeing_passes=2,
    ),
    experiment_name="packing_camera",
    logger="tensorboard",
    upload_model=False,
    save_interval=50,
    max_iterations=20_000,
  )
