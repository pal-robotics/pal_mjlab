"""A policy that sees: it reads each image once, remembers, and commands."""

import copy
from typing import NamedTuple

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import RNN, EmpiricalNormalization, HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import nn
from torch.utils.checkpoint import checkpoint

from pal_mjlab.tasks.manipulation.rl.reader import PatchReader

IMAGES_AT_ONCE = 1536
"""Learning from an image takes 2 MB of GPU memory, so this limits it to 3 GB."""


class Images(NamedTuple):
  """Images kept for learning, by number."""

  patches: torch.Tensor
  own: torch.Tensor
  """What the robot felt when the image was drawn, (images, own_dim), as observed."""


class ImageModel(MLPModel):
  """Reads the newest image, puts it beside what the robot feels, remembers, commands.

  Step by step, `obs` holds the newest `patches` of every robot, and in `fresh` whether
  they were drawn at this very step. Only then are they read. For whole sequences (with
  `masks`), `obs["image"]` holds the number of the image in use, within `images`.

  Beside the commands, the model says what `obs["where"]` holds: its last answer is in
  `where`, in the same units.
  """

  is_recurrent = True

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] = (256, 128),
    activation: str = "elu",
    obs_normalization: bool = True,
    distribution_cfg: dict | None = None,
    rnn_type: str = "lstm",
    rnn_hidden_dim: int = 256,
    rnn_num_layers: int = 1,
    grid: tuple[int, int] = (16, 28),
  ) -> None:
    if rnn_type != "lstm":
      raise ValueError(f"The memory is an LSTM, not {rnn_type!r}")
    self.latent_dim = rnn_hidden_dim
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims,
      activation,
      obs_normalization,
      distribution_cfg,
    )
    where_dim = obs["where"].shape[-1]
    self.reader = PatchReader(self.obs_dim, grid, obs["patches"].shape[-1])
    now_dim = self.reader.out + self.obs_dim
    self.memory = RNN(now_dim, rnn_hidden_dim, rnn_num_layers)
    # From the memory alone, places in rooms never seen come out 0.4 cm (7 %) worse.
    self.where_head = nn.Sequential(
      nn.Linear(rnn_hidden_dim + now_dim, 256), nn.ELU(), nn.Linear(256, where_dim)
    )
    self.where_normalizer = EmpiricalNormalization(where_dim)
    self.reading: torch.Tensor | None = None
    """Of each robot's newest image."""
    self.where: torch.Tensor | None = None
    self.images: Images | None = None
    """What whole sequences are read from."""

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    own = super().get_latent(obs)
    if masks is None:
      self.reading = self._look(obs)
      now = torch.cat([self.reading, own], -1)
      latent = self.memory(now).squeeze(0)
    else:
      # Padding has number 0. That costs at most one reading, whose result is not used.
      numbers, which = obs["image"].squeeze(-1).unique(return_inverse=True)
      readings = self._read(self.images, numbers)
      # The reading at the start is not taken from the hidden state: its image is among
      # `images`, so that the reader learns from it.
      now = torch.cat([readings[which], own], -1)
      latent = self.memory(now, masks, hidden_state[:2])
      now = unpad_trajectories(now, masks)
    self.where = self.where_normalizer.inverse(
      self.where_head(torch.cat([latent, now], -1))
    )
    return latent

  @property
  def where_spread(self) -> torch.Tensor:
    """Running spread of each number in `obs["where"]`."""
    return self.where_normalizer.std + self.where_normalizer.eps

  @torch.no_grad()
  def read_again(self, num_robots: int) -> None:
    """Read the images in use, the first of `images`, after the weights have changed."""
    self.reading = self._read(
      self.images, torch.arange(num_robots, device=self.images.own.device)
    )

  def reset(
    self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None
  ) -> None:
    if dones is not None:
      self.memory.reset(dones)
      if self.reading is not None:
        self.reading = self.reading * (dones != 1)[:, None]
    elif hidden_state is None:
      self.memory.reset()
      self.reading = None
    else:
      self.memory.reset(hidden_state=hidden_state[:2])
      self.reading = hidden_state[2].squeeze(0)

  def get_hidden_state(self) -> HiddenState:
    """The LSTM's two states and the reading in use, each (layers, robots, size)."""
    if self.reading is None:
      return None
    return *self.memory.hidden_state, self.reading[None]

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    raise NotImplementedError("Only needed to imitate a teacher")

  def update_normalization(self, obs: TensorDict) -> None:
    super().update_normalization(obs)
    self.where_normalizer.update(obs["where"])

  def as_jit(self) -> nn.Module:
    raise NotImplementedError("Export to ONNX instead")

  def as_onnx(self) -> nn.Module:
    return _OnnxImageModel(self)

  def _get_latent_dim(self) -> int:
    return self.latent_dim

  def _look(self, obs: TensorDict) -> torch.Tensor:
    """The reading in use at this step."""
    newest = Images(obs["patches"], obs["own"])
    if self.reading is None:
      return self._read(newest, torch.arange(len(obs), device=newest.own.device))
    fresh = obs["fresh"].squeeze(-1).nonzero().squeeze(-1)
    if len(fresh) == 0:
      return self.reading
    # Not in place: the hidden state of the last step may still have to be stored.
    return self.reading.index_copy(0, fresh, self._read(newest, fresh))

  def _read(self, images: Images, numbers: torch.Tensor) -> torch.Tensor:
    def read(some: torch.Tensor) -> torch.Tensor:
      return self.reader(images.patches[some], self.obs_normalizer(images.own[some]))

    parts = numbers.split(IMAGES_AT_ONCE)
    if len(parts) > 1 and torch.is_grad_enabled():
      # Each part is read once more for its gradients, instead of keeping all in memory.
      return torch.cat([checkpoint(read, some, use_reentrant=False) for some in parts])
    return torch.cat([read(some) for some in parts])


class _OnnxImageModel(nn.Module):
  """One robot, one step, in float32. The hidden state goes in and out."""

  is_recurrent = True
  input_names = ("patches", "own", "fresh", "h_in", "c_in", "reading_in")
  output_names = ("actions", "where", "h_out", "c_out", "reading_out")

  def __init__(self, model: ImageModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.reader = copy.deepcopy(model.reader)
    self.lstm = copy.deepcopy(model.memory.rnn)
    self.mlp = copy.deepcopy(model.mlp)
    self.where_head = copy.deepcopy(model.where_head)
    self.where_mean = nn.Buffer(model.where_normalizer.mean)
    self.where_spread = nn.Buffer(model.where_spread.clone())
    if model.distribution is None:
      self.command = nn.Identity()
    else:
      self.command = model.distribution.as_deterministic_output_module()

  def forward(
    self,
    patches: torch.Tensor,
    own: torch.Tensor,
    fresh: torch.Tensor,
    h: torch.Tensor,
    c: torch.Tensor,
    reading: torch.Tensor,
  ) -> tuple[torch.Tensor, ...]:
    own = self.obs_normalizer(own)
    # Not `torch.where`: the exporter would give its result the name of our output.
    new = fresh.float()
    reading = new * self.reader(patches, own) + (1 - new) * reading.squeeze(0)
    now = torch.cat([reading, own], -1)
    latent, (h, c) = self.lstm(now[None], (h, c))
    latent = latent.squeeze(0)
    where = self.where_head(torch.cat([latent, now], -1))
    where = where * self.where_spread + self.where_mean
    return self.command(self.mlp(latent)), where, h, c, reading[None]

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    state = torch.zeros(self.lstm.num_layers, 1, self.lstm.hidden_size)
    return (
      torch.zeros(1, len(self.reader.position), self.reader.project[1].in_features),
      torch.zeros(1, self.reader.question_from_own.in_features),
      torch.ones(1, 1, dtype=torch.bool),
      state,
      state.clone(),
      torch.zeros(1, 1, self.reader.out),
    )
