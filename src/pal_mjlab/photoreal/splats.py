"""Reading Gaussian splat scans."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_CHUNK = 256
_SH_C0 = 0.28209479177387814
_PLY_TYPES = {
  "char": "i1",
  "uchar": "u1",
  "short": "<i2",
  "ushort": "<u2",
  "int": "<i4",
  "uint": "<u4",
  "float": "<f4",
  "double": "<f8",
}


@dataclass(frozen=True)
class Splats:
  position: np.ndarray
  """float32 (n, 3), metres, z up."""
  rotation: np.ndarray
  """float32 (n, 4), w x y z, unit length."""
  scale: np.ndarray
  """float32 (n, 3), standard deviations in metres."""
  rgba: np.ndarray
  """float32 (n, 4), sRGB colour and opacity, 0 to 1."""


def load_splats(path: Path) -> Splats:
  """Read a splat PLY, as trainers export it or as PlayCanvas compresses it.

  Only the colour that is the same from every side is read: mujoco_warp's splats have no
  other.
  """
  try:
    elements = _read_ply(Path(path).read_bytes())
    vertex = elements.get("vertex", np.empty(0))
    names = vertex.dtype.names or ()
    if len(vertex) == 0:
      raise ValueError("it holds no splats")
    if "packed_position" in names and "chunk" in elements:
      return _unpack(elements["chunk"], vertex)
    if "f_dc_0" in names:
      return _activate(vertex)
    raise ValueError("it holds points, but they are not splats")
  except ValueError as error:
    raise ValueError(f"Cannot read splats from {path}: {error}") from error


def save_splats(path: Path, splats: Splats) -> None:
  """Write a splat PLY as trainers export it, which any splat editor opens."""
  solid = np.clip(splats.rgba[:, 3], 1e-6, 1 - 1e-6)
  columns = {
    **dict(zip("xyz", splats.position.T, strict=True)),
    **{f"f_dc_{i}": (splats.rgba[:, i] - 0.5) / _SH_C0 for i in range(3)},
    "opacity": np.log(solid / (1 - solid)),
    **{f"scale_{i}": np.log(splats.scale[:, i]) for i in range(3)},
    **{f"rot_{i}": splats.rotation[:, i] for i in range(4)},
  }
  table = np.zeros(len(solid), [(name, "<f4") for name in columns])
  for name, column in columns.items():
    table[name] = column
  header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(table)}"]
  header += [f"property float {name}" for name in columns]
  Path(path).write_bytes(
    "\n".join([*header, "end_header\n"]).encode() + table.tobytes()
  )


def flat_on_floor(splats: Splats, floor_z: float) -> float:
  """The fraction of the splats at the floor that lie flat on it.

  Close to 1 where the scan is made of discs. Some trainers leave needles instead, and
  there it says nothing.
  """
  near = np.abs(splats.position[:, 2] - floor_z) < 0.05
  return float(lies_flat(splats)[near].mean()) if near.any() else 0.0


def lies_flat(splats: Splats) -> np.ndarray:
  """bool (n,): whether a splat's thinnest axis is within 20 degrees of vertical."""
  return np.abs(thin_axes(splats)[:, 2]) > np.cos(np.radians(20))


def thin_axes(splats: Splats) -> np.ndarray:
  """float32 (n, 3): the direction in which each splat is thinnest, of either sign."""
  w, x, y, z = splats.rotation.T
  # The splats' own axes, in the coordinates of the scan.
  axes = np.stack(
    [
      np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1),
      np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1),
      np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1),
    ],
    1,
  )
  return axes[np.arange(len(axes)), splats.scale.argmin(1)]


def _read_ply(content: bytes) -> dict[str, np.ndarray]:
  head, mark, body = content.partition(b"end_header\n")
  lines = head.decode("ascii", "replace").split("\n")
  if not mark or lines[0].strip() != "ply":
    raise ValueError("it has no complete PLY header")
  if "format binary_little_endian 1.0" not in (line.strip() for line in lines):
    raise ValueError("only binary little-endian PLY is supported")

  layout: list[tuple[str, int, list[tuple[str, str]]]] = []
  for words in (line.split() for line in lines):
    if words[:1] == ["element"]:
      layout.append((words[1], int(words[2]), []))
    elif words[:1] == ["property"]:
      if words[1] not in _PLY_TYPES:
        raise ValueError(f"it has a '{words[1]}' property, which splats do not")
      layout[-1][2].append((words[2], _PLY_TYPES[words[1]]))

  elements, offset = {}, 0
  for name, count, fields in layout:
    table = np.dtype(fields)
    if offset + count * table.itemsize > len(body):
      raise ValueError(f"it ends before its last {name}")
    elements[name] = np.frombuffer(body, table, count, offset)
    offset += count * table.itemsize
  return elements


def _columns(table: np.ndarray, *names: str) -> np.ndarray:
  missing = [name for name in names if name not in (table.dtype.names or ())]
  if missing:
    raise ValueError(f"it has no {', '.join(missing)}")
  return np.stack([table[name] for name in names], 1).astype(np.float32)


def _splats(position, rotation, scale, rgba) -> Splats:
  rotation = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
  arrays = (position, rotation, scale, np.clip(rgba, 0, 1))
  return Splats(*(array.astype(np.float32) for array in arrays))


def _activate(vertex: np.ndarray) -> Splats:
  colour = 0.5 + _SH_C0 * _columns(vertex, "f_dc_0", "f_dc_1", "f_dc_2")
  opacity = 1 / (1 + np.exp(-_columns(vertex, "opacity")))
  return _splats(
    _columns(vertex, "x", "y", "z"),
    _columns(vertex, "rot_0", "rot_1", "rot_2", "rot_3"),
    np.exp(_columns(vertex, "scale_0", "scale_1", "scale_2")),
    np.concatenate([colour, opacity], 1),
  )


def _unpack(chunks: np.ndarray, vertex: np.ndarray) -> Splats:
  count = len(vertex)
  if len(chunks) * _CHUNK < count:
    raise ValueError("it has too few chunks for its splats")
  chunk = np.arange(count) // _CHUNK

  def levels(name: str, *fields: tuple[int, int]) -> np.ndarray:
    """Fields of (lowest bit, width) as fractions of their largest value."""
    if name not in (vertex.dtype.names or ()):
      raise ValueError(f"it has no {name}")
    packed = vertex[name]
    parts = [
      (packed >> low & (1 << width) - 1) / ((1 << width) - 1) for low, width in fields
    ]
    return np.stack(parts, 1).astype(np.float32)

  def spread(fraction: np.ndarray, *names: str) -> np.ndarray:
    low = _columns(chunks, *(f"min_{name}" for name in names))[chunk]
    high = _columns(chunks, *(f"max_{name}" for name in names))[chunk]
    return low + fraction * (high - low)

  xyz = ((21, 11), (11, 10), (0, 11))
  position = spread(levels("packed_position", *xyz), "x", "y", "z")
  scale = spread(levels("packed_scale", *xyz), "scale_x", "scale_y", "scale_z")
  rgba = levels("packed_color", (24, 8), (16, 8), (8, 8), (0, 8))
  if "min_r" in (chunks.dtype.names or ()):
    rgba[:, :3] = spread(rgba[:, :3], "r", "g", "b")

  # The largest component is left out: its place, then the other three in order.
  others = (levels("packed_rotation", (20, 10), (10, 10), (0, 10)) - 0.5) * np.sqrt(2)
  left_out = vertex["packed_rotation"] >> 30
  rotation = np.empty((count, 4), np.float32)
  is_other = np.arange(4) != left_out[:, None]
  rotation[is_other] = others.reshape(-1)
  rotation[~is_other] = np.sqrt(np.maximum(0, 1 - (others**2).sum(1)))
  return _splats(position, rotation, np.exp(scale), rgba)
