"""The frozen DINOv3 gives the features that it was chosen for."""

from pathlib import Path

import numpy as np
import pytest
import torch
from pal_mjlab.photoreal.encoder import PatchEncoder

_WEIGHTS = next(
  (
    folder / "backbones/dinov3_vits16"
    for folder in Path(__file__).resolve().parents
    if (folder / "backbones/dinov3_vits16/comparison.npz").is_file()
  ),
  None,
)
"""With `comparison.npz`: four pictures and the features on which DINOv3 was compared."""

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or _WEIGHTS is None,
  reason="needs a GPU and the weights of DINOv3",
)


@pytest.fixture(scope="module")
def encoder() -> PatchEncoder:
  return PatchEncoder(_WEIGHTS, device="cuda:0")


@pytest.fixture(scope="module")
def comparison() -> tuple[torch.Tensor, torch.Tensor]:
  stored = np.load(_WEIGHTS / "comparison.npz")
  return tuple(torch.from_numpy(stored[k]).cuda() for k in ("rgb", "features"))


@pytest.mark.parametrize("count", [1, 5])
def test_shape_and_type(encoder, count: int) -> None:
  features = encoder(torch.zeros(count, 120, 212, 3, dtype=torch.uint8, device="cuda"))

  assert features.shape == (count, 448, 384)
  assert features.dtype == torch.float16


def test_same_as_the_test_that_chose_it(encoder, comparison) -> None:
  rgb, features = comparison
  difference = (encoder(rgb).float() - features.float()).abs()

  # On average, because bfloat16 rounds single numbers by up to 0.07, and turning the
  # patches by angles that differ in the last digit already moves some by 0.04.
  assert difference.mean() < 4e-3
  assert difference.max() < 0.1


def test_many_pictures_need_little_memory(encoder, comparison) -> None:
  rgb, _ = comparison
  few, many = encoder(rgb), rgb.repeat(150, 1, 1, 1)
  torch.cuda.reset_peak_memory_stats()
  before = torch.cuda.memory_allocated()
  features = encoder(many)
  peak = torch.cuda.max_memory_allocated() - before

  assert peak - features.nbytes < 1.3e9
  assert (features[-4:].float() - few.float()).abs().mean() < 4e-3


def test_features_are_not_held_twice(encoder, comparison, monkeypatch) -> None:
  # Those of 4,096 robots are 1.4 GB.
  monkeypatch.setattr("pal_mjlab.photoreal.encoder._AT_ONCE", 4)
  many = comparison[0].repeat(150, 1, 1, 1)
  torch.cuda.reset_peak_memory_stats()
  before = torch.cuda.memory_allocated()
  features = encoder(many)

  assert torch.cuda.max_memory_allocated() - before < 1.5 * features.nbytes


def test_nothing_to_train(encoder, comparison) -> None:
  features = encoder(comparison[0])

  assert not features.requires_grad
  assert not any(p.requires_grad for p in encoder.parameters())


def test_patches_run_along_the_rows(encoder, comparison) -> None:
  # What covers the lower right of a picture changes the patches there the most.
  rgb = comparison[0][:1].clone()
  before = encoder(rgb)
  rgb[:, 90:, 160:] = 255
  change = (encoder(rgb) - before).float().norm(dim=-1).view(16, 28)

  assert change[12:, 22:].mean() > 3 * change[:8, :14].mean()
