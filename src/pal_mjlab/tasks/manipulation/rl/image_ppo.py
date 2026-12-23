"""PPO for policies that see, whose network also has to say where things are."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

from pal_mjlab.tasks.manipulation.rl.image_model import ImageModel
from pal_mjlab.tasks.manipulation.rl.image_pool import ImageRolloutStorage


class ImagePPO(PPO):
  """rsl_rl's PPO, with images kept once and the loss of the `where` output added.

  Args:
    where_loss_coef: weight of that loss, in which every number counts in units of its
      own running spread.
    where_points: names of the points in `obs["where"]`, and the column where the x, y, z
      of each begin. How far off the network places them is logged in cm.
  """

  actor: ImageModel
  storage: ImageRolloutStorage

  def __init__(
    self,
    actor: ImageModel,
    critic: torch.nn.Module,
    storage: RolloutStorage,
    where_loss_coef: float = 1.0,
    where_points: dict[str, int] | None = None,
    **settings,
  ) -> None:
    super().__init__(actor, critic, storage, **settings)
    # The update of rsl_rl has one place for another loss on the same batch. It is meant
    # for mirror symmetry, which recurrent policies cannot use.
    self.symmetry = _WhereLoss(
      where_loss_coef, where_points or {}, self.num_mini_batches
    )

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> "ImagePPO":
    steps = cfg["num_steps_per_env"]
    # rsl_rl's own storage would hold the patches of every step. It is replaced at once.
    alg = PPO.construct_algorithm(obs, env, cfg | {"num_steps_per_env": 1}, device)
    alg.storage = ImageRolloutStorage(
      "rl", env.num_envs, steps, obs, [env.num_actions], device
    )
    return alg

  def act(self, obs: TensorDict) -> torch.Tensor:
    actions = super().act(obs)
    self.transition.observations = self.storage.keep(obs)
    return actions

  def update(self) -> dict[str, float]:
    self.actor.images = self.storage.images
    losses = super().update()
    losses["where"] = losses.pop("symmetry")
    # The next rollout begins with images that were read before this update. Learning will
    # read them with the new weights, so the robots have to as well.
    self.actor.read_again(self.storage.num_envs)
    return losses | self.symmetry.errors_in_cm()


class _WhereLoss:
  """How far the network's `where` is from the truth, in the place of rsl_rl's `Symmetry`."""

  use_mirror_loss = True

  def __init__(self, coef: float, points: dict[str, int], measured: int) -> None:
    self.mirror_loss_coeff = coef
    self.points = points
    self.measured = measured
    """How many minibatches of an update count for the errors: those of the first pass.
    The later passes see robots again that were just learned by heart."""
    self.errors: dict[str, list[torch.Tensor]] = {name: [] for name in points}

  def augment_batch(self, batch: RolloutStorage.Batch, size: int) -> None:
    pass

  def compute_loss(
    self, actor: ImageModel, batch: RolloutStorage.Batch, size: int
  ) -> torch.Tensor:
    wrong = actor.where - unpad_trajectories(batch.observations["where"], batch.masks)
    for name, first in self.points.items():
      if len(self.errors[name]) == self.measured:
        continue
      distance = wrong[..., first : first + 3].detach().norm(dim=-1)
      self.errors[name].append(distance.median())
    wrong = wrong / actor.where_spread
    return F.smooth_l1_loss(wrong, torch.zeros_like(wrong), beta=0.1)

  def errors_in_cm(self) -> dict[str, float]:
    """Median distances in what the last update had not yet learned from."""
    errors = {
      f"{name}_cm": 100 * torch.stack(medians).mean().item()
      for name, medians in self.errors.items()
    }
    self.errors = {name: [] for name in self.points}
    return errors


class ImageRunner(ManipulationOnPolicyRunner):
  """mjlab's runner for manipulation, for tasks whose `rl_cfg` is an `ImagePolicyCfg`.

  Its checkpoints hold all that learning goes on with: the running means and spreads are
  part of the networks, and a new episode begins with a new image.
  """


@dataclass
class ImageModelCfg(RslRlModelCfg):
  hidden_dims: tuple[int, ...] = (256, 128)
  obs_normalization: bool = True
  distribution_cfg: dict | None = field(
    default_factory=lambda: {
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    }
  )
  rnn_type: str | None = "lstm"
  grid: tuple[int, int] = (16, 28)
  """Rows and columns of patches."""
  class_name: str = f"{ImageModel.__module__}:{ImageModel.__name__}"


@dataclass
class ImagePpoCfg(RslRlPpoAlgorithmCfg):
  learning_rate: float = 3e-4
  where_loss_coef: float = 1.0
  where_points: dict[str, int] = field(default_factory=dict)
  """Points in `where` to log, by name, and the column where the x, y, z of each begin."""
  class_name: str = f"{ImagePPO.__module__}:{ImagePPO.__name__}"


@dataclass
class ImagePolicyCfg(RslRlOnPolicyRunnerCfg):
  """The environment gives the groups `own`, `critic`, `where`, `patches` and `fresh`."""

  num_steps_per_env: int = 40
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {"actor": ("own",), "critic": ("critic",)}
  )
  actor: ImageModelCfg = field(default_factory=ImageModelCfg)
  critic: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      hidden_dims=(512, 256, 128), obs_normalization=True
    )
  )
  algorithm: ImagePpoCfg = field(default_factory=ImagePpoCfg)
