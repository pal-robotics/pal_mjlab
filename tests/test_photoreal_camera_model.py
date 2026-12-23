"""What the camera makes of the light: exposure, blur, noise, tone."""

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")

from pal_mjlab.photoreal.camera_model import CameraModel
from pal_mjlab.photoreal.room import all_of, pack_srgb

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

DEVICE = "cuda:0"


def _scene(num_envs: int = 1, seed: int = 0, size=(120, 212)) -> np.ndarray:
  """Smooth light with a bright window in it."""
  rng = np.random.default_rng(seed)
  y, x = np.mgrid[: size[0], : size[1]] / size[1]
  waves = rng.uniform(5, 20, (num_envs, 3, 2))
  light = 0.25 + 0.2 * np.sin(waves[..., :1, None] * x + waves[..., 1:, None] * y)
  light = np.moveaxis(light, 1, -1)
  light[:, 10:40, 20:60] = 3.0
  return light.astype(np.float32)


def _expose(
  camera, light, elapsed=np.inf, velocity=None, chosen=None, out=None, keep=True
):
  """One image, as (num_envs, h, w, 3) uint8."""
  num_envs = len(light)
  linear = wp.array(light, dtype=wp.vec3h, device=DEVICE)
  if velocity is not None:
    velocity = wp.array(velocity, dtype=wp.vec2h, device=DEVICE)
  if out is None:
    out = wp.zeros(light.shape[:3], dtype=wp.uint32, device=DEVICE)
  if chosen is None:
    chosen = range(num_envs)
  waited = torch.full((num_envs,), float(elapsed), device=DEVICE)
  ids = wp.array(list(chosen), dtype=wp.int32, device=DEVICE)
  camera.expose(linear, velocity, waited, ids, out)
  if keep:
    camera.keep(torch.isin(torch.arange(num_envs, device=DEVICE), wp.to_torch(ids)))
  return out.numpy().view(np.uint8).reshape(*light.shape[:3], 4)[..., :3].copy()


def _linear(image: np.ndarray) -> np.ndarray:
  x = image / 255.0
  return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def test_untouched_it_only_packs() -> None:
  light = _scene(2)
  linear = wp.array(light, dtype=wp.vec3h, device=DEVICE)
  packed = wp.zeros(light.shape[:3], dtype=wp.uint32, device=DEVICE)
  pack_srgb(linear, all_of(2, DEVICE), packed)
  expected = packed.numpy().view(np.uint8).reshape(*light.shape[:3], 4)[..., :3]
  velocity = np.full((*light.shape[:3], 2), 50.0)

  assert np.array_equal(
    _expose(CameraModel(2, DEVICE), light, velocity=velocity), expected
  )


def test_first_image_is_exposed_well() -> None:
  camera = CameraModel(3, DEVICE)
  camera.automatic[:] = 1
  light = (
    _scene().repeat(3, 0) * np.array([0.25, 1, 4], np.float32)[:, None, None, None]
  )
  means = _linear(_expose(camera, light)).mean((1, 2, 3))

  assert means == pytest.approx(np.full(3, camera.MEAN), rel=0.05)


def test_exposure_follows_the_light_slowly() -> None:
  camera = CameraModel(1, DEVICE)
  camera.automatic[:] = 1
  light = _scene()
  settled = _linear(_expose(camera, light)).mean()
  means = [_linear(_expose(camera, 4 * light, 0.04)).mean() for _ in range(38)]

  assert means[0] > 1.8 * settled  # it needs time, as eyes do
  assert means[-1] == pytest.approx(settled, rel=0.02)
  assert (np.diff(means) < 0.002).all()


def test_exposure_bias_counts_in_stops() -> None:
  camera = CameraModel(3, DEVICE)
  camera.exposure_bias[:] = torch.tensor([-1.0, 0.0, 1.0])
  images = _linear(_expose(camera, np.full((3, 8, 8, 3), 0.2, np.float32)))

  assert images.mean((1, 2, 3)) == pytest.approx(np.array([0.1, 0.2, 0.4]), rel=0.02)


def test_a_dark_room_is_not_amplified_forever() -> None:
  camera = CameraModel(1, DEVICE)
  camera.automatic[:] = 1

  assert _linear(_expose(camera, np.full((1, 8, 8, 3), 1e-4, np.float32))).max() < 0.02
  assert _expose(camera, np.zeros((1, 8, 8, 3), np.float32)).max() == 0


def test_white_balance_scales_the_channels() -> None:
  camera = CameraModel(1, DEVICE)
  camera.white_balance[:] = torch.tensor([1.5, 1.0, 0.5])
  image = _linear(_expose(camera, np.full((1, 8, 8, 3), 0.3, np.float32)))

  assert image[0, 4, 4] == pytest.approx(np.array([0.45, 0.3, 0.15]), rel=0.02)


@pytest.mark.parametrize("level", [0.05, 0.4])
def test_noise_grows_with_the_light(level) -> None:
  shot, read = 0.001, 0.005
  camera = CameraModel(1, DEVICE)
  camera.noise[:] = torch.tensor([shot, read])
  light = np.full((1, 120, 212, 3), level, np.float32)
  image = _linear(_expose(camera, light))

  assert image.mean() == pytest.approx(level, rel=0.01)
  assert image.std() == pytest.approx(np.sqrt(level * shot + read**2), rel=0.05)


def test_noise_is_new_everywhere_and_repeatable() -> None:
  light = np.full((4, 60, 60, 3), 0.3, np.float32)

  def film(num_envs: int, seed: int = 0) -> list[np.ndarray]:
    camera = CameraModel(num_envs, DEVICE, seed)
    camera.noise[:, 0] = 0.002
    return [_expose(camera, light[:num_envs], 0.04).astype(float) for _ in range(2)]

  first, second = film(4)
  apart = [(first, second), (first[0], first[1]), (first[..., 0], first[..., 1])]
  for a, b in apart:
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.05
  assert np.array_equal(film(4)[1], second)
  assert np.array_equal(film(2)[1], second[:2])  # whatever the number of environments
  assert not np.array_equal(film(4, seed=1)[1], second)


def test_blur_spreads_light_and_keeps_it() -> None:
  camera = CameraModel(1, DEVICE)
  camera.blur[:] = 0.6
  light = np.zeros((1, 40, 40, 3), np.float32)
  light[:, :, 20] = 0.8
  image = _linear(_expose(camera, light))[0, 20, :, 0]

  assert image.sum() == pytest.approx(0.8, rel=0.02)
  columns = np.arange(40) - 20
  assert np.sqrt((image * columns**2).sum() / image.sum()) == pytest.approx(
    0.6, abs=0.07
  )


@pytest.mark.parametrize("along", [(1, 0), (0, 1)])
def test_motion_smears_along_the_way(along) -> None:
  camera = CameraModel(1, DEVICE)
  camera.exposure_time[:] = 0.03
  light = np.zeros((1, 40, 40, 3), np.float32)
  light[:, :, 20] = 0.8
  velocity = np.broadcast_to(np.array(along) * 200.0, (1, 40, 40, 2))  # 6 pixels
  image = _linear(_expose(camera, light, velocity=velocity))[0, 20, :, 0]

  if along == (1, 0):
    assert (image > 0.05).sum() == pytest.approx(6, abs=1)
    assert image.sum() == pytest.approx(0.8, rel=0.05)
    assert (image * np.arange(40)).sum() / image.sum() == pytest.approx(20, abs=0.3)
  else:
    assert image == pytest.approx(light[0, 20, :, 0], abs=0.01)


def test_tone_adds_contrast() -> None:
  camera = CameraModel(3, DEVICE)
  camera.tone[:] = torch.tensor([0.0, 0.5, -0.5])
  ramp = np.linspace(0, 1, 64, dtype=np.float32)[None, None, :, None]
  plain, more, less = _expose(camera, np.broadcast_to(ramp, (3, 8, 64, 3)).copy())[
    :, 0, :, 0
  ].astype(int)

  dark, light = plain < 100, plain > 156
  assert (more[dark] <= plain[dark]).all() and (more[light] >= plain[light]).all()
  assert (less[dark] >= plain[dark]).all() and (less[light] <= plain[light]).all()
  assert (np.diff(more) >= 0).all() and (np.diff(less) >= 0).all()
  assert more[0] == less[0] == 0 and more[-1] == less[-1] == 255


def test_the_others_wait() -> None:
  camera, alone = CameraModel(2, DEVICE), CameraModel(2, DEVICE)
  for each in (camera, alone):
    each.automatic[:] = 1
    each.noise[:, 0] = 0.001
  light = _scene(2)
  out = wp.zeros(light.shape[:3], dtype=wp.uint32, device=DEVICE)
  first = _expose(camera, light, out=out)
  second = _expose(camera, 4 * light, 0.04, chosen=[0], out=out)
  _expose(alone, light)

  assert np.array_equal(first[1], second[1]) and not np.array_equal(first[0], second[0])
  # It goes on as if it had not been there.
  third = _expose(camera, light, 0.04, out=out)
  assert np.array_equal(third[1], _expose(alone, light, 0.04)[1])


def test_looking_twice_at_a_picture_does_not_take_another() -> None:
  camera, light = CameraModel(2, DEVICE), np.full((2, 8, 8, 3), 0.2, np.float32)
  camera.automatic[:], camera.noise[:, 0] = 1, 0.001
  _expose(camera, light)
  once = _expose(camera, 4 * light, 0.04, keep=False)
  twice = _expose(camera, 4 * light, 0.04, keep=False)
  camera.keep(torch.tensor([True, False], device=DEVICE))
  after = _expose(camera, 4 * light, 0.04)

  assert np.array_equal(once, twice)
  assert after[0].mean() < once[0].mean() and np.array_equal(after[1], once[1])
