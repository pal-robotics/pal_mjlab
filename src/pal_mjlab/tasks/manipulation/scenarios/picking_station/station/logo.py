"""Mecalux's logo, drawn anew as outlines: a badge and seven letters."""

import numpy as np

from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.geometry import (
  circle,
)

_STEM = 0.29
"""How wide the strokes are, as a share of the height of the letters."""


def _arc(cx, cy, rx, ry, a0, a1, n=12):
  t = np.radians(np.linspace(a0, a1, n))
  return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def _letters() -> list[tuple[np.ndarray, float]]:
  """Each letter in units of its height, and how far it is to the next."""
  s = _STEM
  m = np.array(
    [
      (0, 0),
      (s, 0),
      (s, 0.58),
      (0.49, 0),
      (0.79, 0),
      (1.28 - s, 0.58),
      (1.28 - s, 0),
      (1.28, 0),
      (1.28, 1),
      (0.90, 1),
      (0.64, 0.36),
      (0.38, 1),
      (0, 1),
    ]
  )
  e = np.array(
    [
      (0, 0),
      (0.92, 0),
      (0.92, 0.22),
      (s, 0.22),
      (s, 0.39),
      (0.84, 0.39),
      (0.84, 0.60),
      (s, 0.60),
      (s, 0.78),
      (0.90, 0.78),
      (0.90, 1),
      (0, 1),
    ]
  )
  c = np.concatenate(
    [
      _arc(0.53, 0.5, 0.53, 0.52, 24, 336, 26),
      _arc(0.53, 0.5, 0.245, 0.275, -28, -332, 22),
    ]
  )
  c[25], c[0] = (1.03, 0.33), (1.03, 0.65)
  c[26], c[-1] = (0.75, 0.37), (0.75, 0.61)
  a = np.array(
    [
      (0, 0),
      (0.31, 0),
      (0.375, 0.20),
      (0.735, 0.20),
      (0.80, 0),
      (1.12, 0),
      (0.735, 1),
      (0.385, 1),
    ]
  )
  ell = np.array([(0, 0), (0.78, 0), (0.78, 0.23), (s, 0.23), (s, 1), (0, 1)])
  u = np.concatenate(
    [
      [(0, 1)],
      _arc(0.50, 0.38, 0.50, 0.40, 180, 360, 18),
      [(1.0, 1), (1.0 - s, 1)],
      _arc(0.50, 0.40, 0.21, 0.20, 0, -180, 12),
      [(s, 1)],
    ]
  )
  x = np.array(
    [
      (0, 0),
      (0.33, 0),
      (0.535, 0.33),
      (0.74, 0),
      (1.08, 0),
      (0.71, 0.52),
      (1.05, 1),
      (0.73, 1),
      (0.54, 0.70),
      (0.36, 1),
      (0.02, 1),
      (0.37, 0.51),
    ]
  )
  return [
    (m, 1.40),
    (e, 0.97),
    (c, 1.03),
    (a, 1.17),
    (ell, 0.81),
    (u, 1.045),
    (x, 1.08),
  ]


_TRIANGLE = np.array([(0.475, 0.30), (0.635, 0.30), (0.555, 0.55)])  # the hole of the A


def logo_outlines(m):
  """Blue outlines with their holes, and grey ones on top, in (to the right, up),
  metres."""
  logo = m.logo
  left, right = -logo.y[0], -logo.y[1]
  high, middle = logo.letters_height, logo.middle_z - 0.003
  letters = _letters()
  text_left = left + logo.badge_diameter + 0.031
  total = sum(step for _, step in letters)
  wide = (right - text_left) / total
  blue, at = [], text_left

  def place(p: np.ndarray, at: float) -> np.ndarray:
    return np.stack([at + p[:, 0] * wide, middle + (p[:, 1] - 0.5) * high], 1)

  for number, (letter, step) in enumerate(letters):
    holes = [place(_TRIANGLE, at)] if number == 3 else []
    blue.append((place(letter, at), holes))
    at += step * wide
  r = logo.badge_diameter / 2
  centre = np.array([left + r, logo.middle_z])
  blue.append((circle(r, 48, centre), []))
  # Light strokes on the badge, in units of its radius, read from the photo.
  strokes = [
    [(-0.60, 0.74), (-0.28, 0.74), (-0.77, -0.44), (-0.93, -0.20), (-0.99, -0.12)],
    [
      (0.33, 0.69),
      (0.66, 0.69),
      (0.18, -0.65),
      (-0.17, -0.65),
      (-0.40, -0.13),
      (-0.31, 0.08),
      (-0.13, -0.39),
      (-0.07, -0.32),
      (-0.28, 0.20),
      (-0.18, 0.40),
      (0.05, -0.03),
    ],
    [
      (0.81, 0.42),
      (0.95, 0.10),
      (0.99, -0.12),
      (0.84, -0.52),
      (0.79, -0.52),
      (0.62, -0.05),
      (0.55, -0.17),
      (0.72, -0.62),
      (0.64, -0.72),
      (0.54, -0.18),
      (0.55, -0.14),
    ],
  ]
  strokes[2] = [(0.80, 0.42), (0.99, -0.02), (0.985, -0.17), (0.70, 0.21)]
  extra = [
    [
      (0.66, 0.12),
      (0.55, -0.18),
      (0.72, -0.64),
      (0.79, -0.53),
      (0.62, -0.10),
      (0.70, 0.02),
    ]
  ]
  grey = [(centre + r * np.array(p), []) for p in strokes + extra]
  return blue, grey
