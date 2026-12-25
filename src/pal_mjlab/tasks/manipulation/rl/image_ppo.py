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
    where_turns: names of the angles in `obs["where"]` that are the same after half a turn,
      and the column where cosine and sine of the double of each begin, at any scale. How
      far off the network turns them is logged in degrees.
    where_in_view: for some of these names, the column of `obs["in_view"]` that says whether
      the thing can be seen. The error is then also logged for these moments alone.
    seeing_passes: how often each update goes over the rollout once more after PPO, for the
      `where` output alone.
    seeing_rate: learning rate of these passes.
    keep_commands_coef: weight of the KL that keeps the commands there as PPO left them.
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
    where_turns: dict[str, int] | None = None,
    where_in_view: dict[str, int] | None = None,
    seeing_passes: int = 0,
    seeing_rate: float = 1e-3,
    keep_commands_coef: float = 1.0,
    **settings,
  ) -> None:
    super().__init__(actor, critic, storage, **settings)
    self.seeing_passes = seeing_passes
    self.keep_commands_coef = keep_commands_coef
    self.seeing_optimizer = torch.optim.Adam(self.actor.parameters(), seeing_rate)
    # The update of rsl_rl has one place for another loss on the same batch. It is meant
    # for mirror symmetry, which recurrent policies cannot use.
    self.symmetry = _WhereLoss(
      where_loss_coef,
      where_points or {},
      where_turns or {},
      where_in_view or {},
      self.num_mini_batches,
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
    losses |= self.symmetry.take_errors()
    if self.seeing_passes:
      losses["seeing_kl"] = self._learn_to_see()
    self.storage.carry_over()
    # The next rollout begins with images that were read before this update. Learning will
    # read them with the new weights, so the robots have to as well.
    self.actor.read_again(self.storage.num_envs)
    return losses

  def _learn_to_see(self) -> float:
    """Learn from the `where` loss alone. Returns how far that moved the commands, as a KL.

    PPO has to go slowly, at a rate that hardly teaches to see, because the commands must not
    move far from those that the rollout was made with. After PPO they may: the next rollout
    is made by the network as it is then. So that what PPO has learned is not lost, the
    commands are held where it left them. After "Phasic Policy Gradient", Cobbe et al., 2021.
    """
    batches = self.storage.recurrent_mini_batch_generator
    with torch.no_grad():
      left = [self._commands(batch) for batch in batches(self.num_mini_batches, 1)]
    self.storage.distribution_params = tuple(
      torch.cat(parts, 1) for parts in zip(*left, strict=True)
    )
    moved = []
    for batch in batches(self.num_mini_batches, self.seeing_passes):
      now = self._commands(batch)
      kl = self.actor.get_kl_divergence(batch.old_distribution_params, now).mean()
      loss = _where_loss(self.actor, batch) + self.keep_commands_coef * kl
      self.seeing_optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      self.seeing_optimizer.step()
      moved.append(kl.detach())
    return torch.stack(moved[-self.num_mini_batches :]).mean().item()

  def _commands(self, batch: RolloutStorage.Batch) -> tuple[torch.Tensor, ...]:
    """What the actor would do in this batch, as the parameters of its distribution."""
    memory = batch.hidden_states[0]
    self.actor(batch.observations, batch.masks, memory, stochastic_output=True)
    return self.actor.output_distribution_params

  def save(self) -> dict:
    return super().save() | {
      "seeing_optimizer_state_dict": self.seeing_optimizer.state_dict()
    }

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    seeing = loaded_dict.get("seeing_optimizer_state_dict")
    if seeing is not None and (load_cfg is None or load_cfg.get("optimizer")):
      self.seeing_optimizer.load_state_dict(seeing)
    return super().load(loaded_dict, load_cfg, strict)


def _where_loss(actor: ImageModel, batch: RolloutStorage.Batch) -> torch.Tensor:
  wrong = (actor.where - _truth(batch)) / actor.where_spread
  return F.smooth_l1_loss(wrong, torch.zeros_like(wrong), beta=0.1)


def _truth(batch: RolloutStorage.Batch) -> torch.Tensor:
  """What the network's `where` should be, step by step."""
  return unpad_trajectories(batch.observations["where"], batch.masks)


def _degrees_off(told: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
  """Between angles of which cosine and sine of the double are given, (..., 2) each."""
  across = told[..., 0] * true[..., 1] - told[..., 1] * true[..., 0]
  return torch.atan2(across, (told * true).sum(-1)).abs().rad2deg() / 2


class _WhereLoss:
  """The loss of the `where` output, in the place of rsl_rl's `Symmetry`."""

  use_mirror_loss = True

  def __init__(
    self,
    coef: float,
    points: dict[str, int],
    turns: dict[str, int],
    in_view: dict[str, int],
    measured: int,
  ) -> None:
    self.mirror_loss_coeff = coef
    self.points, self.turns, self.in_view = points, turns, in_view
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
    if self.batches < self.measured:
      self._measure(actor.where.detach(), batch)
    self.batches += 1
    return _where_loss(actor, batch)

  def _measure(self, told: torch.Tensor, batch: RolloutStorage.Batch) -> None:
    true = _truth(batch)
    for name, first in self.points.items():
      which = slice(first, first + 3)
      distance = 100 * (told[..., which] - true[..., which]).norm(dim=-1)
      self._note(name, "cm", distance, batch)
    for name, first in self.turns.items():
      which = slice(first, first + 2)
      self._note(
        name, "turn_deg", _degrees_off(told[..., which], true[..., which]), batch
      )

  def _note(
    self, name: str, unit: str, error: torch.Tensor, batch: RolloutStorage.Batch
  ) -> None:
    self.errors[f"{name}_{unit}"].append(error.median())
    if name in self.in_view:
      in_view = unpad_trajectories(batch.observations["in_view"], batch.masks)
      # NaN if there is none, which `nanmean` leaves out.
      seen = error[in_view[..., self.in_view[name]]].nanmedian()
      self.errors[f"{name}_in_view_{unit}"].append(seen)

  def take_errors(self) -> dict[str, float]:
    """Median errors in what the last update had not yet learned from."""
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
  where_turns: dict[str, int] = field(default_factory=dict)
  """Angles in `where` to log, by name, and the column where each begins. See `ImagePPO`."""
  seeing_passes: int = 0
  """Passes for the `where` output alone, after PPO's. See `ImagePPO`."""
  seeing_rate: float = 1e-3
  keep_commands_coef: float = 1.0
  where_in_view: dict[str, int] = field(default_factory=dict)
  """For some of these names, the column of the group `in_view`. See `ImagePPO`."""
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
