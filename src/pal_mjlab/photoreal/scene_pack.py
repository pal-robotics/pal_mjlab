"""Scene packs: places to stand in a scan, and what can be seen from them."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from pal_mjlab.photoreal.bake import Probes, bake_probes, draw_splats
from pal_mjlab.photoreal.cubemap import FACE_AXES, face_directions, face_tangent
from pal_mjlab.photoreal.splats import Splats, lies_flat

FORMAT_VERSION = 2
HEADINGS = 24
"""One every 15 degrees, the first along +x, counter-clockwise."""
CAMERA_HEIGHT = 1.385
"""Of the torso D435i in the robot's default pose, metres above the floor."""
HEIGHT_SPREAD = 0.075
"""How far the panoramas are above and below that, metres."""
PROBE_OFFSETS = (
  (0.15, 0.15, HEIGHT_SPREAD),
  (-0.15, -0.15, HEIGHT_SPREAD),
  (0.15, -0.15, -HEIGHT_SPREAD),
  (-0.15, 0.15, -HEIGHT_SPREAD),
)

_CELL = 0.05
_SOLID = 0.5
"""Opacity over a cell of the floor plan from which it counts as covered."""
_SPECK_CELLS = 8
"""Islands of up to this many cells in a free floor are stray splats, not furniture."""
_REFLECTION = 0.25
"""How far below a floor its reflections can pass for one, metres."""
_BODY = (0.1, 1.9)
"""Heights above the floor that the robot takes up, metres."""
_BODY_RADIUS = 0.35
_WORKSPACE = 1.0
"""Side of the free square in front of the robot, metres."""
_CANDIDATE_STEP = 0.25
_FEWEST_HEADINGS = 3
_PREVIEW_PIXELS = 64
_LARGEST_HOLE = 0.01


@dataclass(frozen=True)
class ScenePack:
  name: str
  source: str
  licence: str
  floor_z: float
  camera_height: float
  spot_xy: np.ndarray
  """float32 (s, 2), where the camera is on the floor plan."""
  clear_headings: np.ndarray
  """bool (s, HEADINGS), where the robot can work and the scan has no holes."""
  probes: Probes
  """Four to a spot, spot by spot, in the order of PROBE_OFFSETS."""
  belongs_to: str = ""
  """The name of something that exists once in the world and stands in this room, if there is
  such a thing. The room is then in its axes, and shown around it where a scene has it."""

  def save(self, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    about = {
      "format": FORMAT_VERSION,
      "name": self.name,
      "source": self.source,
      "licence": self.licence,
      "scale": 1.0,
      "up": "z",
      "floor_z": self.floor_z,
      "camera_height": self.camera_height,
      "spot_xy": self.spot_xy.tolist(),
      "clear_headings": self.clear_headings.astype(int).tolist(),
      "probe_position": self.probes.position.tolist(),
      "belongs_to": self.belongs_to,
    }
    # Images first: a folder with a scene.json is a complete one, also while baking again.
    (folder / "scene.json").unlink(missing_ok=True)
    np.save(folder / "rgb.npy", self.probes.rgb)
    np.save(folder / "distance.npy", self.probes.distance)
    (folder / "scene.json").write_text(json.dumps(about, indent=1))

  @staticmethod
  def load(folder: Path) -> "ScenePack":
    """Read a pack. Its images stay on the disk until they are used."""
    about = json.loads((folder / "scene.json").read_text())
    if about["format"] != FORMAT_VERSION:
      raise ValueError(
        f"{folder} is a scene pack of format {about['format']}, not {FORMAT_VERSION}: "
        "bake it again"
      )
    return ScenePack(
      name=about["name"],
      source=about["source"],
      licence=about["licence"],
      floor_z=about["floor_z"],
      camera_height=about["camera_height"],
      spot_xy=np.array(about["spot_xy"], np.float32),
      clear_headings=np.array(about["clear_headings"], bool),
      probes=Probes(
        position=np.array(about["probe_position"], np.float32),
        rgb=np.load(folder / "rgb.npy", mmap_mode="r"),
        distance=np.load(folder / "distance.npy", mmap_mode="r"),
      ),
      belongs_to=about.get("belongs_to", ""),
    )


def make_pack(
  splats: Splats,
  name: str,
  source: str,
  licence: str,
  camera_height: float = CAMERA_HEIGHT,
  spots: int = 8,
  height_spread: float = HEIGHT_SPREAD,
) -> ScenePack:
  """Bake the panoramas of up to `spots` places in a scan.

  For a camera that also goes far up or down, spread the panoramas over its heights.
  """
  floor_z = find_floor(splats)
  xy, clear = find_spots(splats, floor_z, camera_height, spots)
  if len(xy) == 0:
    raise ValueError(
      f"{name}: no place to stand with a metre free and no holes in view"
    )
  cameras = np.c_[xy, np.full(len(xy), floor_z + camera_height)]
  offsets = np.array(PROBE_OFFSETS) * [1, 1, height_spread / HEIGHT_SPREAD]
  positions = (cameras[:, None] + offsets).reshape(-1, 3)
  return ScenePack(
    name=name,
    source=source,
    licence=licence,
    floor_z=floor_z,
    camera_height=camera_height,
    spot_xy=xy,
    clear_headings=clear,
    probes=bake_probes(splats, positions),
  )


def find_floor(splats: Splats) -> float:
  """Height of the lowest large level surface."""
  flat = lies_flat(splats)
  height = splats.position[flat, 2].astype(np.float64)
  wide = np.sort(splats.scale[flat], 1)[:, 1:]
  area = wide.prod(1) * splats.rgba[flat, 3]
  if len(height) == 0:
    raise ValueError("no level surface in the scan: is z up?")

  layers, layer = np.unique(np.floor(height / _CELL), return_inverse=True)
  layer_area = np.bincount(layer, area)
  lowest = layers[layer_area >= 0.2 * layer_area.max()][0]
  # A glossy floor has reflections in the scan as well, fainter and below it.
  above = (layers >= lowest) & (layers <= lowest + round(_REFLECTION / _CELL))
  lowest = layers[above][layer_area[above].argmax()]
  # The surface may straddle two layers: take its middle. Splats count one by one here,
  # or a few large blurs under the floor would outvote all of its detail.
  here = np.abs(height / _CELL - (lowest + 1)) <= 1
  return float(np.median(height[here]))


def find_spots(
  splats: Splats, floor_z: float, camera_height: float, count: int
) -> tuple[np.ndarray, np.ndarray]:
  """Up to `count` places to stand, as far from each other as they can be.

  Returns:
    float32 (s, 2) positions of the camera on the floor plan, and bool (s, HEADINGS).
  """
  xy, clear = _free_places(splats, floor_z)
  if len(xy) > 0:
    eyes = np.c_[xy, np.full(len(xy), floor_z + camera_height)]
    clear &= _share_of_holes(splats, eyes) <= _LARGEST_HOLE
    usable = clear.sum(1) >= _FEWEST_HEADINGS
    xy, clear = xy[usable], clear[usable]

  # Start from the place with most freedom, then always take the farthest from the rest.
  kept: list[int] = []
  score = clear.sum(1).astype(np.float64)
  while len(kept) < min(count, len(xy)):
    kept.append(int(score.argmax()))
    away = np.linalg.norm(xy - xy[kept[-1]], axis=1)
    score = away if len(kept) == 1 else np.minimum(score, away)
  return xy[kept].astype(np.float32), clear[kept]


def _bearings() -> np.ndarray:
  return np.arange(HEADINGS) * 2 * np.pi / HEADINGS


def _free_places(splats: Splats, floor_z: float) -> tuple[np.ndarray, np.ndarray]:
  """Places on a grid with room for the robot and for work in three directions or more."""
  low, high = np.percentile(splats.position[:, :2], [0.1, 99.9], axis=0)
  low = low - 4 * _CELL
  shape = tuple(np.ceil((high - low) / _CELL).astype(int) + 4)
  floor = _coverage(splats, low, shape, floor_z - 0.075, floor_z + 0.075)
  body = _coverage(splats, low, shape, floor_z + _BODY[0], floor_z + _BODY[1])
  free = _without_specks((floor >= _SOLID) & (body < _SOLID))
  free[[0, -1]] = free[:, [0, -1]] = False  # whatever is outside lands on the border

  def all_free(places: np.ndarray, around: np.ndarray) -> np.ndarray:
    cell = np.floor((places[:, None] + around - low) / _CELL).astype(int)
    cell = np.clip(cell, 0, np.array(shape) - 1)
    return free[cell[..., 0], cell[..., 1]].all(1)

  steps = np.arange(-20, 21) / 40
  square = np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 2)
  body_disc = 2 * _BODY_RADIUS * square[np.linalg.norm(square, axis=1) <= 0.5]
  ahead = _WORKSPACE * (square + [0.5, 0])

  grid = [np.arange(a, b, _CANDIDATE_STEP) for a, b in zip(low, high, strict=True)]
  places = np.stack(np.meshgrid(*grid), -1).reshape(-1, 2)
  places = places[all_free(places, body_disc)]
  clear = np.zeros((len(places), HEADINGS), bool)
  for i, bearing in enumerate(_bearings()):
    c, s = np.cos(bearing), np.sin(bearing)
    clear[:, i] = all_free(places, ahead @ np.array([[c, s], [-s, c]]))
  enough = clear.sum(1) >= _FEWEST_HEADINGS
  return places[enough], clear[enough]


def _without_specks(free: np.ndarray) -> np.ndarray:
  islands, _ = ndimage.label(~free, np.ones((3, 3)))
  small = np.bincount(islands.ravel()) <= _SPECK_CELLS
  return free | small[islands]


def _coverage(
  splats: Splats, origin: np.ndarray, shape: tuple[int, ...], low: float, high: float
) -> np.ndarray:
  """Opacity between two heights, summed over the cells of the floor plan.

  A splat wider than a cell is spread over all the cells it covers. Scans of plain walls
  are made of few, large splats, and their centres alone would leave gaps to walk through.
  """
  w, x, y, z = splats.rotation.astype(np.float64).T
  axes = np.stack(
    [
      np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1),
      np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1),
      np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1),
    ],
    1,
  )  # (n, axis, xyz)
  order = np.argsort(splats.scale, 1)[:, ::-1]
  row = np.arange(len(order))
  wide, wider = splats.scale[row, order[:, 1]], splats.scale[row, order[:, 0]]
  along = axes[row, order[:, 0]] * wider[:, None]
  across = axes[row, order[:, 1]] * wide[:, None]

  total = np.zeros(int(np.prod(shape)))

  def add(chosen: np.ndarray, a: float, b: float, weight: np.ndarray) -> None:
    at = splats.position[chosen] + a * along[chosen] + b * across[chosen]
    cell = np.floor((at[:, :2] - origin) / _CELL).astype(int)
    inside = (
      ((cell >= 0) & (cell < shape)).all(1) & (at[:, 2] > low) & (at[:, 2] < high)
    )
    index = np.ravel_multi_index(tuple(cell[inside].T), shape)
    np.add.at(total, index, weight[inside])

  opacity = splats.rgba[:, 3]
  # Sizes double from one level to the next, and so do the points put on each splat.
  level = np.ceil(np.log2(np.maximum(wider / (_CELL / 2), 1))).astype(int)
  for i in np.unique(np.minimum(level, 5)):
    chosen = np.flatnonzero(np.minimum(level, 5) == i)
    if i == 0:
      add(chosen, 0, 0, opacity[chosen])
      continue
    step = 0.5**i
    share = np.minimum(1, step * wider[chosen] / _CELL)
    share = share * np.minimum(1, step * wide[chosen] / _CELL)
    points = np.arange(-1.5, 1.5 + step / 2, step)
    for a in points:
      for b in points:
        add(chosen, a, b, opacity[chosen] * share)
  return total.reshape(shape)


def _share_of_holes(splats: Splats, eyes: np.ndarray) -> np.ndarray:
  """How much of the view is missing from the scan, (k, HEADINGS).

  The view is what the camera can see at a heading: 45 degrees to either side, from level
  to 65 degrees down.
  """
  n = _PREVIEW_PIXELS
  _, distance = draw_splats(
    splats,
    np.repeat(eyes, 6, 0),
    np.tile(FACE_AXES, (len(eyes), 1, 1)),
    2 * np.degrees(np.arctan(face_tangent(n))),
    n,
    n,
    samples=1,
  )
  x, y, z = np.moveaxis(face_directions(n).reshape(-1, 3), -1, 0)
  aside = np.arctan2(y, x) - _bearings()[:, None]
  aside = np.abs((aside + np.pi) % (2 * np.pi) - np.pi)
  seen = (aside < np.radians(45)) & (z < 0) & (z > -np.sin(np.radians(65)))
  holes = distance.reshape(len(eyes), -1) == 0
  return holes.astype(np.float32) @ seen.T.astype(np.float32) / seen.sum(1)
