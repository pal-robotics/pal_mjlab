"""The benchmark counts its own memory, whatever else runs on the card."""

import subprocess
import sys

import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from pal_mjlab.photoreal.bench import own_gpu_mib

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
