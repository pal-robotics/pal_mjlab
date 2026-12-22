"""Splat files, written here in both kinds of PLY and read back."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("mujoco_warp", minversion="4.2")

from pal_mjlab.photoreal.level_scan import cut_out, level_scan
from pal_mjlab.photoreal.splats import (
  Splats,
  flat_on_floor,
  lies_flat,
  load_splats,
  save_splats,
)
from photoreal_rooms import ROOM_HALF, join, make_room, reflections

_CHUNK = 256
_SH_C0 = 0.28209479177387814


def _random_splats(count: int) -> Splats:
  rng = np.random.default_rng(0)
  rotation = rng.normal(size=(count, 4))
  return Splats(
    position=rng.uniform([-1.5, -1.5, 0], [1.5, 1.5, 2.5], (count, 3)).astype("f4"),
    rotation=(rotation / np.linalg.norm(rotation, axis=1)[:, None]).astype("f4"),
    scale=np.exp(rng.uniform(-6, -2, (count, 3))).astype("f4"),
    rgba=rng.uniform(0.02, 0.98, (count, 4)).astype("f4"),
  )


def _write_ply(path: Path, elements: dict[str, np.ndarray]) -> None:
  kinds = {"<f4": "float", "<u4": "uint", "|u1": "uchar", "<i4": "int"}
  header = ["ply", "format binary_little_endian 1.0", "comment made by a test"]
  for name, table in elements.items():
    header.append(f"element {name} {len(table)}")
    for field in table.dtype.names:
      header.append(f"property {kinds[table.dtype[field].str]} {field}")
  body = b"".join(table.tobytes() for table in elements.values())
  path.write_bytes("\n".join([*header, "end_header\n"]).encode() + body)


def _table(columns: dict[str, np.ndarray], kind: str) -> np.ndarray:
  count = len(next(iter(columns.values())))
  table = np.zeros(count, [(name, kind) for name in columns])
  for name, column in columns.items():
    table[name] = column
  return table


def _pack(values: np.ndarray, bits: tuple[int, ...]) -> np.ndarray:
  """Values from 0 to 1 into one integer, the first in the highest bits."""
  packed = np.zeros(len(values), np.uint32)
  for column, width in zip(values.T, bits, strict=True):
    level = np.round(column * (2**width - 1)).astype(np.uint32)
    packed = (packed << np.uint32(width)) | level
  return packed


def _write_compressed(
  path: Path, splats: Splats, colour_bounds: bool, harmonics: bool
) -> None:
  count = len(splats.position)
  chunk = np.arange(count) // _CHUNK
  bounds: dict[str, np.ndarray] = {}

  def within_chunk(values: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    blocks = [values[chunk == c] for c in range(chunk[-1] + 1)]
    low = np.array([block.min(0) for block in blocks])
    high = np.array([block.max(0) for block in blocks])
    for i, name in enumerate(names):
      bounds[f"min_{name}"], bounds[f"max_{name}"] = low[:, i], high[:, i]
    return (values - low[chunk]) / (high - low)[chunk]

  position = within_chunk(splats.position, ("x", "y", "z"))
  scale = within_chunk(np.log(splats.scale), ("scale_x", "scale_y", "scale_z"))
  rgb = splats.rgba[:, :3]
  if colour_bounds:
    rgb = within_chunk(rgb, ("r", "g", "b"))

  largest = np.abs(splats.rotation).argmax(1)
  sign = np.sign(splats.rotation[np.arange(count), largest])
  others = np.array(
    [np.delete(q, i) for q, i in zip(splats.rotation, largest, strict=True)]
  )
  rotation = _pack(others * sign[:, None] / np.sqrt(2) + 0.5, (10, 10, 10))
  packed = {
    "packed_position": _pack(position, (11, 10, 11)),
    "packed_rotation": largest.astype(np.uint32) << np.uint32(30) | rotation,
    "packed_scale": _pack(scale, (11, 10, 11)),
    "packed_color": _pack(np.c_[rgb, splats.rgba[:, 3]], (8, 8, 8, 8)),
  }
  elements = {"chunk": _table(bounds, "<f4"), "vertex": _table(packed, "<u4")}
  if harmonics:
    rest = {f"f_rest_{i}": np.full(count, 7) for i in range(9)}
    elements["sh"] = _table(rest, "|u1")
  _write_ply(path, elements)


def _write_standard(path: Path, **columns: np.ndarray) -> None:
  _write_ply(path, {"vertex": _table(columns, "<f4")})


def _numbered(name: str, values: np.ndarray) -> dict[str, np.ndarray]:
  return {f"{name}_{i}": values[:, i] for i in range(values.shape[1])}


def test_standard_file(tmp_path: Path) -> None:
  original = _random_splats(5)
  colour = (original.rgba[:, :3] - 0.5) / _SH_C0
  opacity = np.log(original.rgba[:, 3] / (1 - original.rgba[:, 3]))
  # The first splat is all zeros in the file; the second is brighter than white.
  colour[0], opacity[0], colour[1] = 0, 0, 5
  _write_standard(
    tmp_path / "scan.ply",
    **dict(zip("xyz", original.position.T, strict=True)),
    nx=np.zeros(5),
    **_numbered("f_dc", colour),
    **_numbered("f_rest", np.ones((5, 9))),
    opacity=opacity,
    **_numbered("scale", np.log(original.scale)),
    **_numbered("rot", 3 * original.rotation),  # files hold them unnormalised
  )
  splats = load_splats(tmp_path / "scan.ply")

  assert np.allclose(splats.position, original.position)
  assert np.allclose(splats.scale, original.scale, rtol=1e-5)
  assert np.allclose(splats.rotation, original.rotation, atol=1e-6)
  assert np.allclose(splats.rgba[0], 0.5)
  assert np.allclose(splats.rgba[1, :3], 1)
  assert np.allclose(splats.rgba[2:], original.rgba[2:], atol=1e-5)
  assert all(a.dtype == np.float32 for a in vars(splats).values())


@pytest.mark.parametrize("colour_bounds", [False, True])
@pytest.mark.parametrize("harmonics", [False, True])
def test_compressed_file(tmp_path: Path, colour_bounds: bool, harmonics: bool) -> None:
  original = _random_splats(600)  # three chunks, the last one short
  _write_compressed(tmp_path / "scan.ply", original, colour_bounds, harmonics)
  splats = load_splats(tmp_path / "scan.ply")

  assert np.abs(splats.position - original.position).max() < 2e-3
  assert np.abs(np.log(splats.scale / original.scale)).max() < 3e-3
  assert np.abs(splats.rgba - original.rgba).max() < 1 / 128
  assert (np.abs((splats.rotation * original.rotation).sum(1)) > 0.9999).all()


@pytest.mark.parametrize(
  "content", ["truncated", "cut header", "a mesh", "no splats", "empty"]
)
def test_bad_file_is_named(tmp_path: Path, content: str) -> None:
  path = tmp_path / "scan.ply"
  _write_compressed(path, _random_splats(600), True, False)
  whole = path.read_bytes()
  if content == "truncated":
    path.write_bytes(whole[:-100])
  elif content == "cut header":
    path.write_bytes(whole[:200])
  elif content == "a mesh":
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
    header += "property float x\nproperty float y\nproperty float z\n"
    header += "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
    path.write_bytes(header.encode() + bytes(12 + 13))
  elif content == "no splats":
    _write_standard(path, x=np.zeros(0))
  else:
    path.write_bytes(b"")

  with pytest.raises(ValueError, match="scan.ply"):
    load_splats(path)


def test_flat_on_floor() -> None:
  count = 200
  rng = np.random.default_rng(0)
  yaw = rng.uniform(0, np.pi, count)
  upright = np.c_[np.cos(yaw), np.zeros((count, 2)), np.sin(yaw)]
  # A quarter turn about x after the yaw: the thin axis ends up level.
  c, s = np.cos(yaw), np.sin(yaw)
  turned = np.c_[c, c, -s, s] / np.sqrt(2)

  def floor(rotation: np.ndarray) -> Splats:
    position = np.c_[rng.uniform(-2, 2, (count, 2)), rng.normal(0, 0.01, count)]
    return Splats(
      position=position.astype("f4"),
      rotation=rotation.astype("f4"),
      scale=np.tile(np.float32([0.05, 0.04, 0.003]), (count, 1)),
      rgba=np.ones((count, 4), np.float32),
    )

  assert flat_on_floor(floor(upright), 0.0) > 0.95
  assert flat_on_floor(floor(turned), 0.0) < 0.05
  assert flat_on_floor(floor(upright), 3.0) == 0  # no floor there


def test_saved_splats_read_back_the_same(tmp_path) -> None:
  splats = _random_splats(1000)
  save_splats(tmp_path / "saved.ply", splats)
  back = load_splats(tmp_path / "saved.ply")

  for name in ("position", "rotation", "scale", "rgba"):
    ours, theirs = getattr(splats, name), getattr(back, name)
    np.testing.assert_allclose(theirs, ours, atol=1e-6, rtol=1e-5, err_msg=name)


def test_levelling_undoes_a_tilted_scan_in_other_units() -> None:
  # The reflections under the floor are not level themselves, and must not count.
  clean = make_room(furniture=False)
  room = join(clean, reflections(tilt_degrees=2.5))
  tilt = np.array([0.1, 0.97, 0.15, -0.2])  # nearly upside down
  tilt /= np.linalg.norm(tilt)
  matrix, turned = np.zeros(9), np.zeros((len(room.position), 4))
  mujoco.mju_quat2Mat(matrix, tilt)
  matrix = matrix.reshape(3, 3)
  for out, own in zip(turned, room.rotation.astype(np.float64), strict=True):
    mujoco.mju_mulQuat(out, tilt, own)
  tilted = Splats(
    position=(room.position @ matrix.T / 2.5 + [3, -1, 7]).astype(np.float32),
    rotation=turned.astype(np.float32),
    scale=room.scale / 2.5,
    rgba=room.rgba,
  )
  # Up is only known to a few degrees, as when it is read off a picture.
  level = level_scan(tilted, up=matrix @ [0.1, -0.05, 1], metres_per_unit=2.5)

  height = level.position[: len(clean.position), 2]
  floor = height < 0.5 * ROOM_HALF[2]
  floor &= lies_flat(level)[: len(height)]
  assert floor.sum() > 10_000
  assert np.abs(height[floor]).max() < 0.01  # 7 m wide: level to a tenth of a degree
  assert flat_on_floor(level, 0.0) > 0.9
  assert height.max() == pytest.approx(2 * ROOM_HALF[2], abs=0.01)
  np.testing.assert_allclose(level.scale, room.scale, rtol=1e-5)


def test_cut_out_keeps_one_room_of_a_scan() -> None:
  room = make_room()
  part = cut_out(room, (-1.0, 0.5, 2.0, 2.5))
  inside = (np.abs(room.position[:, 0] - 0.5) < 1.5) & (
    np.abs(room.position[:, 1] - 1.5) < 1
  )

  assert 0 < inside.sum() < len(inside)
  for name in ("position", "rotation", "scale", "rgba"):
    assert np.array_equal(getattr(part, name), getattr(room, name)[inside])
