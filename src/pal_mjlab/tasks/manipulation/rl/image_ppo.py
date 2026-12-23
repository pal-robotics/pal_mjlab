"""PPO for policies that see, whose network also has to say where things are."""

from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

from pal_mjlab.tasks.manipulation.rl.image_model import ImageModel
from pal_mjlab.tasks.manipulation.rl.image_pool import ImageRolloutStorage
from pal_mjlab.tasks.manipulation.rl.runner import TargetRunner


class ImagePPO(PPO):
  """rsl_rl's PPO, with images kept once and the loss of the `where` output added.

  Args:
    where_loss_coef: weight of that loss, in which every number counts in units of its
      own running spread.
    where_points: names of the points in `obs["where"]`, and the column where the x, y, z
      of each begin. How far off the network places them is logged in cm.
    where_in_view: for some of these names, the column of `obs["in_view"]` that says whether
      the point can be seen. The error is then also logged for these moments alone.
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
    where_in_view: dict[str, int] | None = None,
    **settings,
  ) -> None:
    super().__init__(actor, critic, storage, **settings)
    # The update of rsl_rl has one place for another loss on the same batch. It is meant
    # for mirror symmetry, which recurrent policies cannot use.
    self.symmetry = _WhereLoss(
      where_loss_coef, where_points or {}, where_in_view or {}, self.num_mini_batches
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

  def __init__(
    self,
    coef: float,
    points: dict[str, int],
    in_view: dict[str, int],
    measured: int,
  ) -> None:
    self.mirror_loss_coeff = coef
    self.points, self.in_view = points, in_view
    self.measured = measured
    """How many minibatches of an update count for the errors: those of the first pass.
    The later passes see robots again that were just learned by heart."""
    self.batches = 0
    self.errors: defaultdict[str, list[torch.Tensor]] = defaultdict(list)

  def augment_batch(self, batch: RolloutStorage.Batch, size: int) -> None:
    pass

  def compute_loss(
    self, actor: ImageModel, batch: RolloutStorage.Batch, size: int
  ) -> torch.Tensor:
    wrong = actor.where - unpad_trajectories(batch.observations["where"], batch.masks)
    if self.batches < self.measured:
      self._measure(100 * wrong.detach(), batch)
    self.batches += 1
    wrong = wrong / actor.where_spread
    return F.smooth_l1_loss(wrong, torch.zeros_like(wrong), beta=0.1)

  def _measure(self, wrong: torch.Tensor, batch: RolloutStorage.Batch) -> None:
    for name, first in self.points.items():
      distance = wrong[..., first : first + 3].norm(dim=-1)
      self.errors[f"{name}_cm"].append(distance.median())
      if name in self.in_view:
        in_view = unpad_trajectories(batch.observations["in_view"], batch.masks)
        # NaN if there is none, which `nanmean` leaves out.
        seen = distance[in_view[..., self.in_view[name]]].nanmedian()
        self.errors[f"{name}_in_view_cm"].append(seen)

  def errors_in_cm(self) -> dict[str, float]:
    """Median distances in what the last update had not yet learned from."""
    errors = {n: torch.stack(e).nanmean().item() for n, e in self.errors.items()}
    self.errors.clear()
    self.batches = 0
    return errors


class ImageRunner(TargetRunner):
  """The runner for tasks whose `rl_cfg` is an `ImagePolicyCfg`.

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
  where_in_view: dict[str, int] = field(default_factory=dict)
  """For names in `where_points`, the column of the group `in_view`. See `ImagePPO`."""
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
