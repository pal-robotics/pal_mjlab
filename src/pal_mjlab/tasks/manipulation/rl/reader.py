"""Attention that picks what matters out of an image's patches."""

import torch
from torch import nn


class PatchReader(nn.Module):
  """A few questions, asked with the robot's own state in mind, look for their patches.

  Each answer says what is there, and where in the image it looked.

  Args:
    own_dim: numbers that the robot feels, normalised.
    grid: rows and columns of patches. They come row by row, from the top left.
  """

  def __init__(
    self,
    own_dim: int,
    grid: tuple[int, int] = (16, 28),
    patch_dim: int = 384,
    questions: int = 8,
    heads: int = 4,
    width: int = 128,
    out: int = 256,
  ) -> None:
    super().__init__()
    self.questions, self.heads, self.out = questions, heads, out
    # A scale and offset of its own would only be absorbed by the layer behind it. Without
    # them, nothing of the normalisation has to be kept for the backward pass.
    self.project = nn.Sequential(
      nn.LayerNorm(patch_dim, elementwise_affine=False), nn.Linear(patch_dim, width)
    )
    self.position = nn.Parameter(0.02 * torch.randn(grid[0] * grid[1], width))
    self.question = nn.Parameter(torch.randn(questions, width))
    self.question_from_own = nn.Linear(own_dim, questions * width)
    self.key = nn.Linear(width, width)
    self.value = nn.Linear(width, width)
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in grid), indexing="ij")
    place = torch.stack([x, y], -1).view(-1, 2)
    self.register_buffer("place", place, persistent=False)
    self.answer = nn.Sequential(
      nn.Linear(questions * (width + 2 * heads), out), nn.LayerNorm(out), nn.ELU()
    )

  def forward(self, patches: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """(images, patches, patch_dim) and (images, own_dim) into (images, out)."""
    seen = self.project(patches.float()) + self.position
    asked = self.question + self.question_from_own(own).unflatten(
      -1, (self.questions, -1)
    )
    query, key, value = (
      x.unflatten(-1, (self.heads, -1)).transpose(1, 2)
      for x in (asked, self.key(seen), self.value(seen))
    )
    likeness = query @ key.transpose(-1, -2) / key.shape[-1] ** 0.5
    attention = likeness.softmax(-1)
    answers = torch.cat([attention @ value, attention @ self.place], -1)
    return self.answer(answers.transpose(1, 2).flatten(1))
