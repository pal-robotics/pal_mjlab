"""Rollouts in which every image is kept once, however many steps look at it."""

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from pal_mjlab.tasks.manipulation.rl.image_model import Images


class ImageRolloutStorage(RolloutStorage):
  """Steps hold the number of the image in use, and `images` holds the images.

  The image that a robot has in use when a rollout ends is in use when the next one
  begins. `carry_over` keeps it, as the image with the robot's own number.

  Args:
    steps_per_image: how long an image is in use. Only for the room to begin with, which
      grows if resets bring more images.
  """

  def __init__(
    self,
    training_type: str,
    num_envs: int,
    num_transitions_per_env: int,
    obs: TensorDict,
    actions_shape: tuple[int, ...] | list[int],
    device: str = "cpu",
    steps_per_image: int = 5,
  ) -> None:
    self.num_images = 0
    self.in_use = torch.zeros(num_envs, 1, dtype=torch.long, device=device)
    """Number of each robot's image."""
    room = int(num_envs * (num_transitions_per_env / steps_per_image + 2))
    self.images = Images(
      *(obs[name].new_zeros(room, *obs[name].shape[1:]) for name in Images._fields)
    )
    super().__init__(
      training_type,
      num_envs,
      num_transitions_per_env,
      self._with_numbers(obs),
      actions_shape,
      device,
    )

  def keep(self, obs: TensorDict) -> TensorDict:
    """Keep the images that are new, and return the step as it can be stored.

    To be called before the environment moves on, which overwrites the patches.
    """
    if self.num_images == 0:
      new = torch.arange(self.num_envs, device=self.device)
    else:
      new = obs["fresh"].squeeze(-1).nonzero().squeeze(-1)
    first, self.num_images = self.num_images, self.num_images + len(new)
    self._make_room()
    for name, kept in self.images._asdict().items():
      torch.index_select(obs[name], 0, new, out=kept[first : self.num_images])
    self.in_use[new, 0] = torch.arange(first, self.num_images, device=self.device)
    return self._with_numbers(obs)

  def carry_over(self) -> None:
    """Drop all images but those in use, once nothing more is learned from the rollout."""
    for kept in self.images:
      kept[: self.num_envs] = kept[self.in_use.squeeze(-1)]
    self.in_use[:, 0] = torch.arange(self.num_envs, device=self.device)
    self.num_images = self.num_envs

  def _with_numbers(self, obs: TensorDict) -> TensorDict:
    return obs.exclude("patches", "fresh").set("image", self.in_use.clone())

  def _make_room(self) -> None:
    room = len(self.images.patches)
    if self.num_images <= room:
      return
    more = max(self.num_images - room, self.num_envs)
    # Rollouts run in inference mode, whose tensors `carry_over` could not write to.
    with torch.inference_mode(False):
      self.images = Images(
        *(
          torch.cat([kept, kept.new_zeros(more, *kept.shape[1:])])
          for kept in self.images
        )
      )
