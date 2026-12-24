"""The benchmark counts its own memory, whatever else runs on the card, and every part."""

import json
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from pal_mjlab.photoreal.bench import (
  BenchCfg,
  bench,
  own_gpu_mib,
  time_packing,
  whole_memory,
)
from pal_mjlab.photoreal.scene_pack import make_pack
from pal_mjlab.tasks.manipulation.mdp.controller import (
  STORED_CONTROLLERS,
  find_controller,
)
from photoreal_rooms import make_room
from PIL import Image
from test_photoreal_encoder import WEIGHTS

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

_HOLD = """
import torch
held = torch.zeros(300 * 2**20, dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()
print("holding", flush=True)
input()
"""


def test_only_its_own_memory_counts() -> None:
  torch.zeros(1, device="cuda")
  before = own_gpu_mib()
  other = subprocess.Popen(
    [sys.executable, "-c", _HOLD], stdin=subprocess.PIPE, stdout=subprocess.PIPE
  )
  try:
    assert other.stdout.readline() == b"holding\n"
    assert before > 0 and abs(own_gpu_mib() - before) < 20
  finally:
    other.communicate(b"\n")

  held = torch.zeros(300 * 2**20, dtype=torch.uint8, device="cuda")
  assert own_gpu_mib() - before == pytest.approx(300, abs=20)
  del held


@pytest.fixture(scope="module")
def cfg(tmp_path_factory) -> BenchCfg:
  if WEIGHTS is None:
    pytest.skip("needs the weights of DINOv3")
  folder = tmp_path_factory.mktemp("packs") / "room"
  make_pack(make_room(), "room", "made up", "CC0", spots=2).save(folder)
  torch.cuda.empty_cache()  # or the features would go where another test had its own
  # The features of 40 images of 8 robots are 105 MiB.
  return BenchCfg(8, (str(folder),), seconds=0.3, encoder=str(WEIGHTS), horizon=40)


def _check(result: dict, parts: tuple[str, ...]) -> None:
  rates = [result[f"{part}_images_per_s"] for part in parts]
  assert min(rates) > 0
  # One after the other, so their times add up.
  whole = 1 / sum(1 / rate for rate in rates)
  assert result["total_images_per_s"] == pytest.approx(whole, rel=0.05)
  assert result["rollout_mib"] == 105
  stored = result["whole_gpu_mib_with_rollout"] - result["whole_gpu_mib"]
  assert stored == pytest.approx(105, abs=25)
  assert sum(result["shares"].values()) == pytest.approx(1, abs=0.02)
  assert set(result["shares"]) == set(parts)


def test_encoding_counts(cfg: BenchCfg) -> None:
  _check(bench(cfg), ("foreground", "room", "camera", "encoder"))


@pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)
def test_physics_counts(cfg: BenchCfg, tmp_path) -> None:
  rooms = tmp_path / "rooms.txt"
  rooms.write_text(cfg.packs[0])
  (tmp_path / "test_rooms.txt").write_text("")
  library = {
    "Wood_a": {"for": ["table"], "metres": 0.8},
    "Cardboard_a": {"for": ["box"], "metres": 0.5},
  }
  for name in library:
    (tmp_path / name).mkdir()
    grey = np.full((8, 8, 3), 90, np.uint8)
    Image.fromarray(grey).save(tmp_path / name / "colour.png")
  (tmp_path / "library.json").write_text(json.dumps(library))
  # The controller by its folder, as where there is no pal_kangaroo_policies.
  folder = str(find_controller("wbc_v2009"))
  files = {"rooms": str(rooms), "textures": str(tmp_path), "controller": folder}

  result = time_packing(replace(cfg, seconds=1.0, **files))

  assert result["images_per_step"] >= 1  # of 8 robots, at 10 Hz
  assert result["whole_gpu_mib_with_rollout"] > result["whole_gpu_mib"]
  spent = result["ms_per_step"]
  assert min(spent[part] for part in ("physics", "render", "encoder")) > 0
  whole = 1000 * result["num_envs"] / result["robot_steps_per_s"]
  assert sum(spent.values()) == pytest.approx(whole, rel=0.05)


_NEED_FOR_A_MOMENT = """
import warp as wp
from pal_mjlab.photoreal.bench import BenchCfg, own_gpu_mib, whole_memory

def draw():
  wp.zeros(400 * 2**20, dtype=wp.uint8, device="cuda:0")
  wp.synchronize_device("cuda:0")

draw()
before = own_gpu_mib()
print(whole_memory(BenchCfg(), None, draw)["whole_gpu_mib"] - before)
"""


def test_memory_that_is_given_back_counts() -> None:
  run = [sys.executable, "-c", _NEED_FOR_A_MOMENT]
  printed = subprocess.run(run, check=True, capture_output=True, text=True).stdout

  assert int(printed.split()[-1]) == pytest.approx(400, abs=40)


@pytest.mark.parametrize("fails", ["pytorch", "warp", "otherwise"])
def test_a_rollout_that_does_not_fit_is_no_error(cfg: BenchCfg, fails: str) -> None:
  drawn = []

  def draw() -> None:
    drawn.append(1)
    if len(drawn) == 2:  # with the rollout in memory
      raise RuntimeError("Failed to allocate 5 bytes" if fails == "warp" else "odd")

  # The features of a million robots are 14 TB.
  few = replace(cfg, num_envs=10**6 if fails == "pytorch" else 2)
  encoder = SimpleNamespace(num_patches=448, dim=384)
  if fails == "otherwise":
    with pytest.raises(RuntimeError, match="odd"):
      whole_memory(few, encoder, draw)
    return
  memory = whole_memory(few, encoder, draw)

  assert memory["whole_gpu_mib"] > 0
  assert memory["whole_gpu_mib_with_rollout"] is None
