"""Places to stand in a scan, and the folder they are stored in."""

import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")

from pal_mjlab.photoreal.bake_scene import BakeSceneCfg, bake_scene
from pal_mjlab.photoreal.report import random_views
from pal_mjlab.photoreal.scene_pack import (
  HEADINGS,
  PROBE_OFFSETS,
  ScenePack,
  find_floor,
  find_spots,
  make_pack,
)
from pal_mjlab.photoreal.splats import Splats, save_splats
from photoreal_rooms import ROOM_HALF, join, keep, make_room, reflections

needs_gpu = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

_CAMERA_HEIGHT = 1.385
_BEARINGS = np.arange(HEADINGS) * 2 * np.pi / HEADINGS


@pytest.fixture(scope="module")
def spots() -> tuple[np.ndarray, np.ndarray]:
  return find_spots(make_room(), 0.0, _CAMERA_HEIGHT, 6)


@pytest.mark.parametrize("furniture", [False, True])
@pytest.mark.parametrize("height", [0.0, -1.32])
def test_floor(furniture: bool, height: float) -> None:
  room = make_room(furniture=furniture)
  room.position[:, 2] += height

  assert abs(find_floor(room) - height) < 0.02


def test_floor_is_not_its_reflection() -> None:
  assert abs(find_floor(join(make_room(), reflections()))) < 0.005


@needs_gpu
def test_spots_have_room_to_stand_and_work(spots) -> None:
  xy, clear = spots
  room = make_room()
  height = room.position[:, 2]
  obstacles = room.position[(height > 0.1) & (height < 1.9), :2]  # walls and boxes

  assert xy.shape == (6, 2) and clear.shape == (6, HEADINGS)
  assert (clear.sum(1) >= 3).all()
  for spot, headings in zip(xy, clear, strict=True):
    offset = obstacles - spot
    assert np.linalg.norm(offset, axis=1).min() > 0.33
    for bearing in _BEARINGS[headings]:
      ahead = offset @ [np.cos(bearing), np.sin(bearing)]
      aside = offset @ [-np.sin(bearing), np.cos(bearing)]
      assert not ((ahead > 0) & (ahead < 0.98) & (np.abs(aside) < 0.48)).any()


@needs_gpu
def test_no_heading_faces_a_wall_closer_than_a_metre(spots) -> None:
  for spot, headings in zip(*spots, strict=True):
    ahead = np.stack([np.cos(_BEARINGS), np.sin(_BEARINGS)], 1)[headings]
    ahead[np.abs(ahead) < 1e-9] = 1e-9
    to_wall = (np.sign(ahead) * ROOM_HALF[:2] - spot) / ahead
    assert to_wall.min() > 0.97


@needs_gpu
def test_wall_of_a_few_large_splats_has_no_gaps() -> None:
  # Plain walls come out of a scan like this: here one across the room at x = 0.
  y, z = np.meshgrid(np.arange(-2.8, 3, 0.8), [0.6, 1.4, 2.2])
  wall = Splats(
    position=np.stack([0 * y, y, z], -1).reshape(-1, 3).astype("f4"),
    rotation=np.tile(np.float32([1, 0, 0, 0]), (y.size, 1)),
    scale=np.tile(np.float32([0.005, 0.4, 0.4]), (y.size, 1)),
    rgba=np.ones((y.size, 4), np.float32),
  )
  xy, clear = find_spots(
    join(make_room(furniture=False), wall), 0.0, _CAMERA_HEIGHT, 200
  )
  corners = np.array([[0, -0.48], [0, 0.48], [0.98, -0.48], [0.98, 0.48]])

  assert len(xy) > 50
  for spot, headings in zip(xy, clear, strict=True):
    for bearing in _BEARINGS[headings]:
      x = spot[0] + corners @ [np.cos(bearing), -np.sin(bearing)]
      assert (np.sign(x) == np.sign(spot[0])).all()


@needs_gpu
def test_specks_are_not_obstacles(spots) -> None:
  # Stray splats a hand above the floor, five to the square metre, as real scans have.
  rng, count = np.random.default_rng(0), 200
  specks = Splats(
    position=rng.uniform([-3.4, -2.9, 0.12], [3.4, 2.9, 0.18], (count, 3)).astype("f4"),
    rotation=np.tile(np.float32([1, 0, 0, 0]), (count, 1)),
    scale=np.full((count, 3), 0.02, np.float32),
    rgba=np.ones((count, 4), np.float32),
  )
  xy, clear = find_spots(join(make_room(), specks), 0.0, _CAMERA_HEIGHT, 6)

  assert len(xy) == 6
  assert clear.sum() > 0.8 * spots[1].sum()


@needs_gpu
def test_spots_are_spread_out(spots) -> None:
  xy, _ = spots
  apart = np.linalg.norm(xy[:, None] - xy[None], axis=-1)

  assert apart[~np.eye(len(xy), dtype=bool)].min() > 0.8


@needs_gpu
def test_heading_that_faces_a_hole_is_dropped() -> None:
  room = make_room(furniture=False)
  open_room = keep(room, room.position[:, 0] < ROOM_HALF[0] - 0.05)
  _, clear = find_spots(open_room, 0.0, _CAMERA_HEIGHT, 4)
  towards_x = np.cos(_BEARINGS) > np.cos(np.radians(45)) - 1e-6

  assert not clear[:, towards_x].any()
  assert clear.any()


@needs_gpu
def test_scan_without_a_usable_spot_is_an_error() -> None:
  room = make_room(furniture=False)
  ceiling = keep(room, room.position[:, 2] > 2.95)

  with pytest.raises(ValueError, match="attic"):
    make_pack(ceiling, name="attic", source="made up", licence="none")


@needs_gpu
def test_pack_survives_the_disk(tmp_path: Path) -> None:
  pack = make_pack(make_room(), "room", "made up", "CC0", spots=2)
  pack.save(tmp_path / "room")
  loaded = ScenePack.load(tmp_path / "room")
  about = json.loads((tmp_path / "room" / "scene.json").read_text())

  assert (about["source"], about["licence"]) == ("made up", "CC0")
  assert (about["scale"], about["up"]) == (1.0, "z")
  for name in ("name", "source", "licence", "floor_z", "camera_height"):
    assert getattr(loaded, name) == getattr(pack, name)
  for name in ("spot_xy", "clear_headings"):
    assert np.array_equal(getattr(loaded, name), getattr(pack, name))
    assert getattr(loaded, name).dtype == getattr(pack, name).dtype
  for name in ("position", "rgb", "distance"):
    assert np.array_equal(getattr(loaded.probes, name), getattr(pack.probes, name))
    assert getattr(loaded.probes, name).dtype == getattr(pack.probes, name).dtype
  # Four panoramas to a spot, around the camera.
  camera = np.c_[pack.spot_xy, np.full(2, pack.floor_z + pack.camera_height)]
  expected = (camera[:, None] + np.array(PROBE_OFFSETS)).reshape(-1, 3)
  assert np.allclose(pack.probes.position, expected, atol=1e-5)


@needs_gpu
def test_a_pack_remembers_its_height(tmp_path: Path) -> None:
  save_splats(tmp_path / "scan.ply", make_room())
  about = {"name": "room", "source": "made up", "licence": "CC0", "spots": 2}
  low = BakeSceneCfg(
    tmp_path / "scan.ply",
    tmp_path / "low",
    camera_height=1.26,
    height_spread=0.17,
    **about,
  )
  bake_scene(low)
  pack = ScenePack.load(tmp_path / "low")
  above = pack.probes.position[:, 2].reshape(-1, 4) - pack.floor_z

  assert pack.camera_height == 1.26
  assert np.allclose(above, [1.43, 1.43, 1.09, 1.09], atol=1e-5)


@needs_gpu
def test_the_default_is_unchanged() -> None:
  pack = make_pack(make_room(), "room", "made up", "CC0", spots=2)
  camera = np.c_[pack.spot_xy, np.full(2, pack.floor_z + 1.385)]
  around = [[0.15, 0.15, 0.075], [-0.15, -0.15, 0.075]]
  around += [[0.15, -0.15, -0.075], [-0.15, 0.15, -0.075]]
  expected = (camera[:, None] + np.array(around)).reshape(-1, 3).astype(np.float32)

  assert np.array_equal(pack.probes.position, expected)


@needs_gpu
def test_a_report_looks_from_all_the_heights() -> None:
  pack = make_pack(make_room(), "room", "made up", "CC0", spots=1)
  spots = np.zeros(500, int)

  def above_floor(heights: tuple[float, float] | None) -> np.ndarray:
    position, _ = random_views(pack, spots, np.random.default_rng(0), heights)
    return position[:, 2] - pack.floor_z

  low, usual = above_floor((1.09, 1.43)), above_floor(None)
  assert low.min() == pytest.approx(1.09, abs=0.01)
  assert low.max() == pytest.approx(1.43, abs=0.01)
  assert usual.min() == pytest.approx(1.385 - 0.15, abs=0.01)
  assert usual.max() == pytest.approx(1.385 + 0.15, abs=0.01)


@needs_gpu
def test_interrupted_second_bake_leaves_no_pack(tmp_path: Path, monkeypatch) -> None:
  pack = make_pack(make_room(), "room", "made up", "CC0", spots=1)
  pack.save(tmp_path)
  save = np.save

  def stop_at_distances(file: Path, array: np.ndarray) -> None:
    if file.name == "distance.npy":
      raise KeyboardInterrupt
    save(file, array)

  monkeypatch.setattr(np, "save", stop_at_distances)
  with pytest.raises(KeyboardInterrupt):
    pack.save(tmp_path)
  with pytest.raises(FileNotFoundError, match="scene.json"):
    ScenePack.load(tmp_path)


def test_pack_of_another_version_is_refused(tmp_path: Path) -> None:
  (tmp_path / "scene.json").write_text(json.dumps({"format": 0}))

  with pytest.raises(ValueError, match="format 0"):
    ScenePack.load(tmp_path)
