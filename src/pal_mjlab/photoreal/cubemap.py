"""Panoramas on the six faces of a cube, and the colour curve of their files.

Each face spans a little more than 90 degrees, so that neighbours share a border one pixel
wide and a lookup between pixels has no seam.
"""

import numpy as np
import warp as wp

FACE_PIXELS = 320

FACE_AXES = np.array(
  # right, up, back
  [
    [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],  # looks along +x
    [[0, 1, 0], [0, 0, 1], [1, 0, 0]],  # -x
    [[1, 0, 0], [0, 0, 1], [0, -1, 0]],  # +y
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],  # -y
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]],  # +z
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],  # -z
  ],
  dtype=np.float64,
).transpose(0, 2, 1)
"""(6, 3, 3): camera to world, with right, up and back as the columns."""


def face_tangent(n: int = FACE_PIXELS) -> float:
  """Tangent of half the angle a face of n pixels spans."""
  return n / (n - 2)


def face_directions(n: int = FACE_PIXELS) -> np.ndarray:
  """Unit directions through the centres of the pixels, (6, n, n, 3)."""
  across = ((np.arange(n) + 0.5) / n * 2 - 1) * face_tangent(n)
  right, up = np.meshgrid(across, -across)
  local = np.stack([right, up, -np.ones_like(right)], -1)
  local /= np.linalg.norm(local, axis=-1, keepdims=True)
  return np.einsum("fij,rcj->frci", FACE_AXES, local)


@wp.func
def face_pixel(direction: wp.vec3, n: wp.int32) -> wp.vec3:
  """Face, column and row where a direction lands. Pixel centres are whole numbers."""
  x, y, z = direction[0], direction[1], direction[2]
  ax, ay, az = wp.abs(x), wp.abs(y), wp.abs(z)
  if ax >= ay and ax >= az:
    face, ahead = wp.where(x > 0.0, 0.0, 1.0), ax
    right, up = wp.where(x > 0.0, -y, y), z
  elif ay >= az:
    face, ahead = wp.where(y > 0.0, 2.0, 3.0), ay
    right, up = wp.where(y > 0.0, x, -x), z
  else:
    face, ahead = wp.where(z > 0.0, 4.0, 5.0), az
    right, up = wp.where(z > 0.0, y, -y), x
  size = wp.float32(n)
  half = 0.5 * (size - 2.0)  # pixels from the centre to 45 degrees
  middle = 0.5 * size - 0.5
  return wp.vec3(face, middle + half * right / ahead, middle - half * up / ahead)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
  return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
  x = np.maximum(x, 0)
  return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
